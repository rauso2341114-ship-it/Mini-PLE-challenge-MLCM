"""CPU checks for the optional hashed bigram embedding on top of (Looped) MiniPLE.

The key property for the experiment is fairness: with the same seed, a model with
the bigram table must start from exactly the same base weights, the same global
RNG state and the same function as the model without it.
"""
from dataclasses import asdict
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW

MIN_COMPARABLE_PARAMS = 131_846_415
MAX_COMPARABLE_PARAMS = 161_145_617

TINY = dict(
    vocab_size=64,
    max_seq_len=16,
    n_layers=4,
    d_model=32,
    d_ff=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    local_window=4,
    attention_pattern="GLLG",
    ple_dim=8,
    attn_backend="sdpa",
    loss_backend="chunked",
    loop_repeats=2,
    loop_start=1,
    loop_end=3,
    loop_step_conditioning=False,
)
TINY_BIGRAM = dict(TINY, bigram_buckets=97, bigram_dim=8)


def build(seed: int, **kwargs) -> tuple[MiniPLE, torch.Tensor]:
    torch.manual_seed(seed)
    model = MiniPLE(MiniPLEConfig(**kwargs))
    return model, torch.get_rng_state()


class BigramEmbeddingTests(unittest.TestCase):
    def test_full_size_parameter_counts_stay_in_band(self):
        bigram = dict(bigram_buckets=98_304, bigram_dim=128)
        table = 98_304 * 128 + 128 * 640  # 12,664,832
        cases = {
            "K1 + bigram": (dict(**bigram), 146_496_016 + table),
            "K2 naive + bigram": (
                dict(loop_repeats=2, loop_step_conditioning=False, **bigram), 146_496_016 + table),
            "K2 cond + bigram": (
                dict(loop_repeats=2, loop_step_conditioning=True, **bigram), 147_168_336 + table),
            "K3 cond + bigram": (
                dict(loop_repeats=3, loop_step_conditioning=True, **bigram), 147_840_656 + table),
            "K2 naive + unigram ablation": (
                dict(loop_repeats=2, loop_step_conditioning=False,
                     bigram_buckets=32_768, bigram_dim=384, bigram_mode="unigram"),
                146_496_016 + 32_768 * 384 + 384 * 640),
        }
        for name, (kwargs, expected) in cases.items():
            with self.subTest(name):
                model = MiniPLE(MiniPLEConfig(**kwargs))
                self.assertEqual(model.num_parameters(), expected)
                self.assertTrue(MIN_COMPARABLE_PARAMS <= expected <= MAX_COMPARABLE_PARAMS)
                del model

    def test_default_is_unchanged_and_old_checkpoints_load(self):
        cfg = MiniPLEConfig()
        self.assertEqual(cfg.bigram_buckets, 0)
        model = MiniPLE(cfg)
        self.assertIsNone(model.bigram_embedding)
        self.assertEqual(model.num_parameters(), 146_496_016)
        old = asdict(MiniPLEConfig(**TINY))
        for key in ("bigram_buckets", "bigram_dim", "bigram_mode"):
            old.pop(key)
        self.assertEqual(MiniPLEConfig.from_checkpoint(old).bigram_buckets, 0)

    def test_same_seed_gives_identical_base_weights_and_rng_state(self):
        base, rng_base = build(1337, **TINY)
        with_bigram, rng_bigram = build(1337, **TINY_BIGRAM)
        self.assertTrue(torch.equal(rng_base, rng_bigram), "bigram init must not touch the global RNG")
        base_state = base.state_dict()
        bigram_state = with_bigram.state_dict()
        extra = set(bigram_state) - set(base_state)
        self.assertEqual(extra, {"bigram_embedding.weight", "bigram_proj.weight"})
        for name, tensor in base_state.items():
            self.assertTrue(torch.equal(tensor, bigram_state[name]), name)
        # The private generator still depends on the seed.
        other, _ = build(1338, **TINY_BIGRAM)
        self.assertFalse(torch.equal(other.bigram_embedding.weight, with_bigram.bigram_embedding.weight))
        again, _ = build(1337, **TINY_BIGRAM)
        self.assertTrue(torch.equal(again.bigram_embedding.weight, with_bigram.bigram_embedding.weight))

    def test_zero_init_makes_the_initial_function_identical(self):
        base, _ = build(1337, **TINY)
        with_bigram, _ = build(1337, **TINY_BIGRAM)
        self.assertEqual(with_bigram.bigram_proj.weight.abs().max().item(), 0.0)
        x = torch.randint(0, 64, (2, 12))
        y = torch.randint(0, 64, (2, 12))
        base.eval()
        with_bigram.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(base._decoder(x), with_bigram._decoder(x)))
            self.assertEqual(base(x, y).item(), with_bigram(x, y).item())

    def test_hash_rows_range_sentinel_and_chunked_prefill(self):
        model, _ = build(0, **TINY_BIGRAM)
        n = model.cfg.bigram_buckets
        x = torch.randint(0, 64, (3, 12))
        rows = model.bigram_ids(x)
        self.assertEqual(rows.shape, x.shape)
        self.assertTrue(((rows >= 0) & (rows < n)).all())
        self.assertTrue((rows[:, 0] == n - 1).all(), "position 0 has no previous token")
        self.assertTrue((rows[:, 1:] < n - 1).all(), "only position 0 uses the reserved row")
        # Same (previous, current) pair -> same row, wherever it appears.
        pair = torch.tensor([[5, 9, 5, 9]])
        r = model.bigram_ids(pair)
        self.assertEqual(r[0, 1].item(), r[0, 3].item())
        # The row depends on the previous token, not only the current one.
        self.assertNotEqual(model.bigram_ids(torch.tensor([[1, 9]]))[0, 1].item(),
                            model.bigram_ids(torch.tensor([[2, 9]]))[0, 1].item())
        # Chunked prefill / cached decode: passing the previous token reproduces the full sequence.
        chunks = [model.bigram_ids(x[:, :5]),
                  model.bigram_ids(x[:, 5:9], x[:, 4:5]),
                  model.bigram_ids(x[:, 9:], x[:, 8:9])]
        self.assertTrue(torch.equal(torch.cat(chunks, dim=1), rows))
        none = torch.full((3, 1), -1, dtype=torch.long)
        self.assertTrue(torch.equal(model.bigram_ids(x, none), rows))

        unigram, _ = build(0, **dict(TINY, bigram_buckets=64, bigram_dim=8, bigram_mode="unigram"))
        self.assertTrue(torch.equal(unigram.bigram_ids(x), x))

    def test_causality_with_an_active_bigram_path(self):
        model, _ = build(3, **TINY_BIGRAM)
        with torch.no_grad():
            model.bigram_proj.weight.normal_(std=0.5)
            for block in model.blocks:
                block.attn.out_proj.weight.normal_(std=0.02)
                block.mlp.fc2.weight.normal_(std=0.02)
        model.eval()
        x = torch.randint(0, 64, (1, 12))
        changed = x.clone()
        changed[0, 7] = (changed[0, 7] + 1) % 64
        with torch.no_grad():
            a = model._decoder(x)
            b = model._decoder(changed)
        self.assertTrue(torch.allclose(a[:, :7], b[:, :7], atol=0, rtol=0))
        self.assertFalse(torch.allclose(a[:, 7:], b[:, 7:]))

    def test_optimizer_groups_and_gradient_flow(self):
        model, _ = build(1337, **TINY_BIGRAM)
        opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        kinds = {}
        for group in opt.param_groups:
            for name in group["param_names"]:
                kinds[name] = group["kind"]
        self.assertEqual(kinds["bigram_embedding.weight"], "adamw")
        self.assertEqual(kinds["bigram_proj.weight"], "muon")
        x = torch.randint(0, 64, (2, 12))
        y = torch.randint(0, 64, (2, 12))
        first = None
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = model(x, y)
            first = loss.item() if first is None else first
            loss.backward()
            opt.step()
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        loss.backward()
        self.assertGreater(model.bigram_proj.weight.abs().max().item(), 0.0)
        self.assertGreater(model.bigram_embedding.weight.grad.abs().max().item(), 0.0)
        self.assertLess(loss.item(), first)

    def test_checkpoint_roundtrip_and_mismatch(self):
        model, _ = build(5, **TINY_BIGRAM)
        restored = MiniPLE(MiniPLEConfig.from_checkpoint(asdict(model.cfg)))
        restored.load_state_dict(model.state_dict(), strict=True)
        x = torch.randint(0, 64, (1, 10))
        model.eval()
        restored.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(model._decoder(x), restored._decoder(x)))
        plain = MiniPLE(MiniPLEConfig(**TINY))
        with self.assertRaises(RuntimeError):
            plain.load_state_dict(model.state_dict(), strict=True)

    def test_invalid_configs_are_rejected(self):
        for bad in (dict(bigram_buckets=-1), dict(bigram_buckets=1),
                    dict(bigram_buckets=10, bigram_dim=0),
                    dict(bigram_buckets=10, bigram_mode="trigram"),
                    dict(bigram_buckets=10, bigram_mode="unigram")):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    MiniPLEConfig(**dict(TINY, **bad)).validate()

    def test_train_cli_flags(self):
        import train
        argv = ["train.py", "--data-dir", "data/x", "--bigram-buckets", "98304",
                "--bigram-dim", "128", "--bigram-mode", "unigram"]
        with mock.patch.object(sys, "argv", argv):
            args = train.parse_args()
        self.assertEqual((args.bigram_buckets, args.bigram_dim, args.bigram_mode), (98304, 128, "unigram"))
        with mock.patch.object(sys, "argv", ["train.py", "--data-dir", "data/x"]):
            args = train.parse_args()
        self.assertEqual(args.bigram_buckets, 0)


if __name__ == "__main__":
    unittest.main()
