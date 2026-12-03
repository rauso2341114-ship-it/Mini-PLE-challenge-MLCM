# What we changed vs the professor's code

**Base:** `spindro/miniple-challenge` v1.1.0 (`99aa2da`), kept untouched on the branch **`professor-v1.1.0`**.
To see every changed line, use the GitHub Compare view: `professor-v1.1.0...main`.

The professor's files stay in their original places because the code depends on those paths: `scripts/train.sh`, the tests, `check_starter.py` and the `from model import ...` imports. Our own material lives only in `team/`.

## Code changes

| File | Change | Who |
|---|---|---|
| `model.py` | Looped Transformer: `loop_repeats` / `loop_start` / `loop_end` config, `LoopStepConditioner` (per-pass RMSNorms, QK-norms, sinks and PLE gate), activation checkpointing on the repeated passes. K=1 is identical to the baseline. | Lorenzo |
| `train.py` | `--loop-*` and `--target-ce` flags (saves `target_checkpoint.pt` at the first qualifying validation), a loop-config check on resume, and a Triton/CUDA-13 compatibility shim. | Lorenzo |
| `inference.py` | The KV cache gets one slot per virtual layer (26 for K=2), not one per block. | Lorenzo |
| `scripts/install.sh` | Patches Triton for hosts with CUDA ≥ 13 drivers. | Lorenzo |
| `scripts/train.sh` | Loop environment variables; gradient checkpointing turns on automatically for K>1; allocator and ptxas settings. **`SEED`** env var (default 1337). | Lorenzo; SEED: Carmine |
| `scripts/pilot.sh` | Round-1 1,000-step pilot: control, cond and naive. | Lorenzo |
| `scripts/pilot_round2.sh`, `scripts/summarize_round2.py` | Round-2 pilot: ablation, second seed, K=3; ledger, environment capture, results archive. | Carmine |
| `scripts/run_3b_experiment.sh` | Full 3B launcher. Updated to v1.1.0: target CE 3.0082439556717873; uses the supplied control after a data-hash check (`RUN_CONTROL_3B=1` trains our own). | Lorenzo; v1.1.0 update: Carmine |
| `scripts/compare_runs.py` | Comparison table and plot from `metrics.jsonl`. | Lorenzo |
| `tests/test_looped_model.py` | 6 CPU tests: exact parameter counts, causality across loops, Muon groups and gradients, checkpointing equivalence, KV-cache slots, pilot launcher. | Lorenzo |
| `model.py`, `train.py`, `scripts/train.sh`, `inference.py` (branch `exp/loop-bigram`) | Optional hashed bigram embedding: `bigram_buckets` / `bigram_dim` / `bigram_mode` config, `--bigram-*` flags, `BIGRAM_*` env vars, previous-token tracking in the KV generator. Off by default (`bigram_buckets=0` is the unchanged model). Initialized after the base model from a private RNG, with a zero output projection, so same-seed runs with and without it share base weights, data order and the initial function. | Carmine |
| `scripts/pilot_bigram.sh`, `scripts/summarize_bigram.py`, `tests/test_bigram.py` (branch `exp/loop-bigram`) | Paired bigram pilot (with/without table per seed, unigram ablation), its summary, and 10 CPU tests. | Carmine |
| `templates/PROPOSAL.md` | Experiment proposal and ledger. Updated to the v1.1.0 target and control. | Lorenzo; update: Carmine |

## Parameter counts (verified on CPU)

| Model | Unique params | Virtual layers | In band (131,846,415–161,145,617) |
|---|---:|---:|---|
| Control K=1 | 146,496,016 | 18 | yes |
| Looped K=2, step-conditioned | 147,168,336 | 26 | yes |
| Looped K=2, naive | 146,496,016 | 26 | yes |
| Looped K=3, step-conditioned | 147,840,656 | 34 | yes |
| Looped K=2 naive + bigram (98,304×128) | 159,160,848 | 26 | yes |
| Looped K=2 cond + bigram | 159,833,168 | 26 | yes |
| Looped K=3 cond + bigram | 160,505,488 | 34 | yes |
| Looped K=2 naive + unigram ablation (32,768×384) | 159,324,688 | 26 | yes |

## History of the port

Lorenzo developed on v1.0.2 in `lawrencee7/miniple-looped`. His 5 commits were replayed onto v1.1.0 with **no conflicts**, and his authorship is preserved.
