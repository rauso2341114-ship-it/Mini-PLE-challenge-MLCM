"""CPU correctness checks for Looped MiniPLE parameter counts, causality, gradients, and checkpoints."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import compare_runs
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from train import DecayMixtureLoader

MIN_COMPARABLE_PARAMS = 131_846_415
MAX_COMPARABLE_PARAMS = 161_145_617


class LoopedMiniPLETests(unittest.TestCase):
    def test_exact_reference_and_looped_parameter_counts(self):
        baseline = MiniPLE(MiniPLEConfig())
        self.assertEqual(baseline.cfg.architecture_version, 2)
        self.assertEqual(baseline.cfg.num_virtual_layers, 18)
        self.assertEqual(baseline.num_parameters(), 146_496_016)
        self.assertIsNone(baseline.loop_step_conditioners)

        candidate = MiniPLE(
            MiniPLEConfig(
                loop_repeats=2,
                loop_start=6,
                loop_end=14,
                loop_step_conditioning=True,
            )
        )
        self.assertEqual(candidate.cfg.architecture_version, 3)
        self.assertEqual(candidate.cfg.num_virtual_layers, 26)
        self.assertEqual(candidate.num_parameters(), 147_168_336)
        self.assertTrue(MIN_COMPARABLE_PARAMS <= candidate.num_parameters() <= MAX_COMPARABLE_PARAMS)

        ablation = MiniPLE(
            MiniPLEConfig(
                loop_repeats=2,
                loop_start=6,
                loop_end=14,
                loop_step_conditioning=False,
            )
        )
        self.assertEqual(ablation.cfg.architecture_version, 3)
        self.assertEqual(ablation.cfg.num_virtual_layers, 26)
        self.assertEqual(ablation.num_parameters(), 146_496_016)
        self.assertIsNone(ablation.loop_step_conditioners)

    def test_strict_causality_across_recurrent_loops(self):
        torch.manual_seed(1337)
        cfg = MiniPLEConfig(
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
            loop_repeats=3,
            loop_start=1,
            loop_end=3,
            loop_step_conditioning=True,
        )
        model = MiniPLE(cfg).eval()
        # Populate non-zero residual projections so every recurrent pass actively transforms tokens.
        with torch.no_grad():
            for block in model.blocks:
                torch.nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=0.05)
                torch.nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=0.05)

        x1 = torch.randint(0, cfg.vocab_size, (2, 12))
        x2 = x1.clone()
        cutoff = 5
        x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 17) % cfg.vocab_size

        with torch.no_grad():
            logits1 = model(x1)["logits"]
            logits2 = model(x2)["logits"]

        torch.testing.assert_close(
            logits1[:, : cutoff + 1],
            logits2[:, : cutoff + 1],
            rtol=0.0,
            atol=1e-5,
        )

    def test_muon_optimizer_groups_and_recurrent_gradient_flow(self):
        for step_cond in (True, False):
            with self.subTest(step_conditioning=step_cond):
                torch.manual_seed(1337)
                cfg = MiniPLEConfig(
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
                    loop_step_conditioning=step_cond,
                )
                model = MiniPLE(cfg)
                opt = MuonAdamW(
                    model,
                    lr=6e-4,
                    muon_lr=8e-4,
                    weight_decay=0.1,
                    betas=(0.9, 0.95),
                )
                x = torch.randint(0, cfg.vocab_size, (2, 12))
                y = torch.randint(0, cfg.vocab_size, (2, 12))

                losses = []
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    loss = model(x, y)
                    self.assertTrue(torch.isfinite(loss))
                    losses.append(loss.item())
                    loss.backward()
                    for name, p in model.named_parameters():
                        self.assertIsNotNone(p.grad, f"Missing gradient for {name}")
                        self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}")
                    opt.step()

                # On step >= 2, zero-initialized residual projections have moved and all paths carry signal.
                opt.zero_grad(set_to_none=True)
                final_loss = model(x, y)
                final_loss.backward()
                self.assertGreater(model.blocks[1].attn.qkv_proj.weight.grad.abs().max().item(), 0.0)
                self.assertGreater(model.blocks[1].mlp.fc1.weight.grad.abs().max().item(), 0.0)
                if step_cond:
                    cond_grad = model.loop_step_conditioners[0][0].ple.gate.weight.grad
                    self.assertGreater(cond_grad.abs().max().item(), 0.0)
                self.assertLess(final_loss.item(), losses[0])

    def test_gradient_checkpointing_matches_eager_on_looped_model(self):
        torch.manual_seed(1337)
        base_kwargs = dict(
            vocab_size=48,
            max_seq_len=12,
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
            loop_step_conditioning=True,
        )
        eager = MiniPLE(MiniPLEConfig(**base_kwargs, gradient_checkpointing=False))
        with torch.no_grad():
            for block in eager.blocks:
                torch.nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=0.02)
                torch.nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=0.02)

        ckpt_model = MiniPLE(MiniPLEConfig(**base_kwargs, gradient_checkpointing=True))
        ckpt_model.load_state_dict(eager.state_dict(), strict=True)

        x = torch.randint(0, 48, (2, 10))
        y = torch.randint(0, 48, (2, 10))
        loss_eager = eager(x, y)
        loss_ckpt = ckpt_model(x, y)
        torch.testing.assert_close(loss_eager, loss_ckpt, rtol=1e-6, atol=1e-6)

        loss_eager.backward()
        loss_ckpt.backward()
        for (name, p_e), (_, p_c) in zip(eager.named_parameters(), ckpt_model.named_parameters()):
            torch.testing.assert_close(p_e.grad, p_c.grad, rtol=1e-5, atol=1e-6, msg=name)

    def test_checkpoint_config_roundtrip_and_kv_cache_slot_validation(self):
        v2_legacy_dict = {
            "architecture_version": 2,
            "vocab_size": 32,
            "max_seq_len": 8,
            "n_layers": 2,
            "d_model": 16,
            "d_ff": 32,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 8,
            "local_window": 4,
            "attention_pattern": "GL",
            "global_nope": True,
            "ple_dim": 4,
            "dropout": 0.0,
            "rope_base": 10000.0,
            "rms_eps": 1e-6,
            "attn_backend": "sdpa",
            "loss_backend": "chunked",
            "ce_chunk_size": 64,
            "gradient_checkpointing": False,
        }
        restored_v2 = MiniPLEConfig.from_checkpoint(v2_legacy_dict)
        self.assertEqual(restored_v2.loop_repeats, 1)
        self.assertEqual(restored_v2.architecture_version, 2)

        loop_cfg = MiniPLEConfig(
            vocab_size=32,
            max_seq_len=8,
            n_layers=4,
            d_model=16,
            d_ff=32,
            n_heads=2,
            n_kv_heads=1,
            head_dim=8,
            local_window=4,
            attention_pattern="GLLG",
            ple_dim=4,
            attn_backend="sdpa",
            loss_backend="chunked",
            loop_repeats=2,
            loop_start=1,
            loop_end=3,
        )
        restored_v3 = MiniPLEConfig.from_checkpoint(asdict(loop_cfg))
        self.assertEqual(restored_v3.architecture_version, 3)
        self.assertEqual(restored_v3.num_virtual_layers, 6)

        model = MiniPLE(restored_v3).eval()
        x = torch.randint(0, 32, (1, 4))
        wrong_cache = [None] * restored_v3.n_layers
        with self.assertRaisesRegex(ValueError, "num_virtual_layers"):
            model._decoder(x, kv_cache=wrong_cache)

        with self.assertRaisesRegex(ValueError, "loop_start and loop_end"):
            MiniPLEConfig(loop_repeats=2, loop_start=14, loop_end=6).validate()

    def test_pilot_launcher_schedule_and_comparison_report(self):
        # Verify pilot token constants satisfy exact update/mixture cycle constraints.
        tokens_per_step = 20 * 2048 * 4
        stage1_tokens = 114_688_000
        decay_tokens = 49_152_000
        mix_start_tokens = 81_920_000
        warmup_tokens = 3_276_800
        stage1_steps = stage1_tokens // tokens_per_step
        decay_steps = decay_tokens // tokens_per_step
        mix_start_steps = mix_start_tokens // tokens_per_step
        stable_mix_steps = stage1_steps - mix_start_steps
        self.assertEqual((mix_start_steps, stage1_steps, decay_steps), (500, 700, 300))
        self.assertEqual((stable_mix_steps * 4) % len(DecayMixtureLoader.stable_pattern), 0)
        self.assertEqual((decay_steps * 4) % len(DecayMixtureLoader.cooldown_pattern), 0)
        self.assertLess(warmup_tokens // tokens_per_step, stage1_steps)

        # Exercise scripts/pilot.sh end-to-end with mock Python/GPU binaries.
        with tempfile.TemporaryDirectory(prefix="miniple-pilot-check-") as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            for name in ("train.sh", "pilot.sh", "compare_runs.py"):
                shutil.copy2(ROOT / "scripts" / name, root / "scripts" / name)
            shutil.copy2(ROOT / "loss_plots.py", root / "loss_plots.py")
            reference = root / "baselines/validation"
            reference.mkdir(parents=True)
            (reference / "val_l2.bin").touch()
            (reference / "tokenizer.json").touch()

            bindir = root / ".venv/bin"
            bindir.mkdir(parents=True)
            mock_py = bindir / "python"
            mock_py.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                "with open(os.environ['CALL_LOG'], 'a') as f:\n"
                "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "if 'prepare_data.py' in sys.argv:\n"
                "    out = pathlib.Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
                "    out.mkdir(parents=True, exist_ok=True)\n"
                "    (out / 'metadata.json').write_text('{}')\n"
                "    sys.exit(0)\n"
                "if '--validate-data-only' in sys.argv:\n"
                "    sys.exit(0)\n"
                "if 'train.py' in sys.argv:\n"
                "    out = pathlib.Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
                "    out.mkdir(parents=True, exist_ok=True)\n"
                "    repeats = 2 if '--loop-repeats' in sys.argv else 1\n"
                "    cond = '--no-loop-step-conditioning' not in sys.argv\n"
                "    loss = 3.42 if repeats == 1 else (3.38 if cond else 3.41)\n"
                "    rows = [\n"
                "        {'time_unix': 100.0, 'event': 'start', 'model_config': {'loop_repeats': repeats, 'loop_step_conditioning': cond}},\n"
                "        {'time_unix': 400.0, 'event': 'train', 'step': 1000, 'tokens': 163840000, 'loss': loss, 'tokens_per_second': 70000.0, 'candidate_max': 32768},\n"
                "        {'time_unix': 700.0, 'event': 'validation', 'step': 1000, 'tokens': 163840000, 'loss': loss},\n"
                "    ]\n"
                "    (out / 'metrics.jsonl').write_text('\\n'.join(json.dumps(r) for r in rows) + '\\n')\n"
                "    (out / 'final_l3_mix.pt').touch()\n"
                "    sys.exit(0)\n"
                "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
            )
            (bindir / "nvidia-smi").write_text(
                '#!/bin/bash\n'
                'if [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n'
            )
            (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
            for file in bindir.iterdir():
                file.chmod(0o755)

            call_log = root / "calls.jsonl"
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"], CALL_LOG=str(call_log))
            result = subprocess.run(["bash", str(root / "scripts/pilot.sh")], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr + "\n" + result.stdout)
            self.assertIn("pilot_control", result.stdout)
            self.assertIn("pilot_looped_cond", result.stdout)
            self.assertIn("pilot_looped_naive", result.stdout)
            self.assertTrue((root / "runs/pilot_comparison.png").exists())

            summaries = [
                compare_runs.load_run_summary(root / "runs" / name)
                for name in ("pilot_control", "pilot_looped_cond", "pilot_looped_naive")
            ]
            self.assertLess(summaries[1]["final_loss"], summaries[0]["final_loss"])


if __name__ == "__main__":
    unittest.main()
