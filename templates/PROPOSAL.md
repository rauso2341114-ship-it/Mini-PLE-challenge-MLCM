# Experiment proposal

- Team / authors: Lorenzo Valenti
- Primary track (A/B/C/D/E/F; specify D objective or F starting condition): **Track A — Lower validation loss at equal token budget** (with **Track B — Token efficiency** to `CE <= 3.0082439556717873` tracked as a secondary benefit on the same scheduled validation grid).
- One-sentence research question: At a matched parameter budget (~146.5M–147.2M unique parameters) and identical 2,999,910,400-token training exposure, does executing MiniPLE's central `LLLG + LLLG` motif recursively (`K = 2` passes) with lightweight per-pass step conditioning achieve lower held-out full-vocabulary next-token cross-entropy than the 18-pass unlooped baseline (`K = 1`)?
- Hypothesis and mechanism: Standard 18-layer MiniPLE (`GG LLLG LLLG LLLG LLLG`) applies each block once (`18` sequential passes). By partitioning the exact same 18 unique blocks into a **6-layer Prelude** (`GG + LLLG`, blocks 0–5), an **8-layer Recurrent Core** (`LLLG + LLLG`, blocks 6–13 executed `K = 2` times), and a **4-layer Coda** (`LLLG`, blocks 14–17), the model performs **26 effective sequential refinement passes** while reusing the heavy attention/MLP matrices of blocks 6–13. Adding lightweight per-pass step conditioning (`RMSNorm`s, learned attention sinks, and `PLEInjection` dedicated to pass `r = 2`, costing only +0.68M parameters / +0.47%) prevents representation collision across recurrent iterations and allows pass 2 to refine latent token representations rather than repeating pass 1. We predict this extra latent compute per token lowers final validation CE by `0.015–0.045` nats at 2,999,910,400 tokens and crosses the `3.008244` target earlier in token count, at the transparent cost of ~40–45% more FLOPs per token.
- Primary metric and exact success criterion: Mean **full-vocabulary next-token cross-entropy (in nats)** over the first `128 × 2048 = 262,144` targets of frozen `baselines/validation/val_l2.bin` at **2,999,910,400** consumed tokens (`18,310` updates), compared directly against the instructor's supplied unchanged `K = 1` assignment baseline (`baselines/3b`, frozen-evaluator CE `3.0082439556717873`), which v1.1.0 allows as the control once all four downloaded training-stream SHA256s match `baselines/3b/data.sha256` (otherwise we train our own control on the same bytes), plus full zero-shot HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`). Success requires lower final validation CE than the matched control beyond typical single-seed noise (`>= 0.01` nats improvement), with consistent benchmark retention/gains.
- Control and treatment (what changes, what is held fixed):
  - **Held fixed**: Reconstructed corpus bytes (`data/ultrafineweb_3b`), frozen tokenizer and validation file, seed (`1337`), effective batch (`20 × 2048 × 4 = 163,840` tokens), optimizer (`MuonAdamW`, Muon `8e-4`, AdamW `6e-4`, weight decay `0.1`), WSD learning-rate schedule, sampled-softmax schedule (`pr360` switching to full softmax at step `12,817`), and the 18 base `MiniPLEBlock` dimensions (`d_model=640`, `d_ff=3072`, `ple_dim=64`).
  - **Changed (single factor)**: `loop_repeats` on the central 8 blocks (`loop_start=6, loop_end=14`) changes from `K = 1` (control, 18 virtual layers) to `K = 2` with step conditioning (candidate, 26 virtual layers).
- Parameters: total / trainable / active / auxiliary; expected peak VRAM:
  - **Control (`K = 1`)**: `146,496,016` total / `146,496,016` trainable / `146,496,016` deployed & active (`0` auxiliary heads).
  - **Candidate (`K = 2`, step-conditioned)**: `147,168,336` total / `147,168,336` trainable / `147,168,336` deployed & active (`+672,320` params = `+0.46%` over reference, centered within the allowed `131,846,415–161,145,617` ±10% band; `0` auxiliary heads).
  - **Ablation (`K = 2`, naive unconditioned loop)**: `146,496,016` total / `146,496,016` trainable (`+0.00%` over reference).
  - **Expected peak VRAM on 1 × RTX 3090 (24 GB)**: ~14–18 GiB in BF16 with FlashAttention-2 + Liger CE (and `< 13 GiB` if `--grad-checkpointing` is needed, verified during the bounded GPU pilot).
- Starting seed or checkpoint SHA256 and inherited training budget: Random initialization from scratch (`seed = 1337`), `0` inherited training tokens (`baselines/` checkpoints are not loaded for training).
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:
  - Pinned `openbmb/Ultra-FineWeb` (`02c85641e3d19a854be2e09139c25adaa9518063`) and `openbmb/Ultra-FineWeb-L3` (`bc3b1ba986fcaef6871b9790a413b16267c2de0f`), prepared once with `prepare_data.py` (`datasets==5.0.1`) into `data/ultrafineweb_3b` and frozen across all runs.
  - Bundled tokenizer SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` and `val_l2.bin` SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`.
  - Default 3-stage curriculum (`L2` until 1,499,955,200 tokens; `75/12.5/12.5` until 2,099,937,280 tokens; `50/25/25` until 2,999,910,400 tokens) with zero repeated document exposures.
- Training token budget, evaluation grid, learning-rate schedule:
  - Exact token budget: **2,999,910,400** predicted tokens (`18,310` optimizer steps × `163,840` tokens/step).
  - Scheduled validation grid: every `250` updates (`40,960,000` tokens) plus final step `18,310`.
  - WSD schedule: linear warmup for `62` steps (`10,158,080` tokens), stable peak LR until step `12,817` (`2,099,937,280` tokens), linear cooldown to `0` at step `18,310`.
- GPU model/allocation, estimated per-run and total GPU-hours:
  - Hardware: `1 × NVIDIA RTX 3090 (24 GB)`.
  - Estimated compute: ~0.8h bounded pilots (`1,000` steps = `163,840,000` tokens each via `scripts/pilot.sh`) + ~11h unchanged `K = 1` control (3B) + ~15.5h step-conditioned `K = 2` candidate (3B) + bounded/full ablation (~0.3–15h depending on remaining GPU budget) ≈ **28–42 GPU-hours total**.
- Pilot, correctness check, and ablation:
  - **CPU correctness suite (`tests/test_looped_model.py`)**: verifies exact parameter counts (`146,496,016` and `147,168,336`), strict causal masking across recurrent passes (mutating future tokens leaves earlier logits unchanged), `MuonAdamW` parameter-group coverage and finite gradients, `gradient_checkpointing` equivalence, KV-cache allocation (`26` virtual cache slots), `v2`/`v3` checkpoint round-tripping, and end-to-end `scripts/pilot.sh` schedule invariants.
  - **Bounded GPU pilot (`scripts/pilot.sh`)**: `1,000`-step (`163,840,000` tokens, preserving exact 50%/70%/100% mixture & WSD proportions and the 250-step validation grid) matched runs for control (`K = 1`), candidate (`K = 2`, step-conditioned), and ablation (`K = 2`, unconditioned) to verify VRAM headroom, throughput (`tok/s`), gradient norms, and validation trajectory before launching 3B runs.
  - **Ablation**: Remove per-pass step conditioning (`--no-loop-step-conditioning`: `K = 2` sharing identical `RMSNorm`s, sinks, and `PLEInjection` across passes 1 and 2, `146,496,016` params) to isolate whether step-specific conditioning is responsible for stable recurrent refinement.
- Stopping conditions and target-checkpoint saving:
  - Runs stop early only on hardware error, OOM, or non-finite loss/gradients during pilot. Full Track A runs train to exact step `18,310` (`final_l3_mix.pt`).
  - `--target-ce 3.0082439556717873` automatically saves `target_checkpoint.pt` at the first scheduled validation crossing `CE <= 3.0082439556717873` to support secondary Track B reporting.
- Final evaluation / untouched test plan:
  - Score `final_l3_mix.pt` (and `target_checkpoint.pt` if reached) with `scripts/evaluate_loss.py` on `baselines/validation` and `scripts/evaluate.py` across the full zero-shot 4-task suite (HellaSwag, PIQA, ARC-Easy, ARC-Challenge, all 15,428 examples without `--limit`). Label validation claims as development-set results until scored on any instructor-held-out test set.
- Primary references and code revisions:
  - Starter handout: `spindro/miniple-challenge` tag `v1.0.2` (`ab78ea3`).
  - Bae et al. (2024), *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA*, arXiv:2410.20672.
  - Geiping et al. (2025), *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, arXiv:2502.05171.
  - Saunshi et al. (2025), *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, arXiv:2502.17416.
- Known risks or uncertainties:
  - Recurrent passes increase activation memory and wall-clock time (~1.4× per update); mitigated by keeping virtual depth moderate (`26` layers) and supporting `--grad-checkpointing` if needed.
  - Summing gradients over 2 passes through blocks 6–13 changes effective gradient statistics on those weights; Muon's Newton-Schulz orthogonalization normalizes matrix update scale, which we monitor via `grad_norm` in the pilot.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| pilot_control | Unchanged `K = 1` baseline pilot (1,000 steps) | 1337 | 163,840,000 | 0.72h (43.1m) | **Completed** (`Val CE = 3.770203`, `PPL = 43.389`, `79,467 tok/s`) | Matched pilot baseline established on RTX 3090 |
| pilot_looped_cond | Step-conditioned `K = 2` on blocks 6–13 (1,000 steps) | 1337 | 163,840,000 | 1.03h (61.7m) | **Completed** (`Val CE = 3.756036`, **`Δ = -0.0142`**, `PPL = 42.778`, `53,038 tok/s`, peak `22.77 GiB`) | Confirmed lower CE at 164M tokens; enable `--grad-checkpointing` by default for `K > 1` |
| pilot_looped_naive | Unconditioned `K = 2` ablation pilot (1,000 steps) | 1337 | 163,840,000 | TBD | OOM at step 2 without full grad checkpointing (`23.55 GiB`); fixed via automatic `--grad-checkpointing` for `K > 1` | Re-run when convenient or alongside 3B session |
| control | Unchanged `K = 1` reference: instructor's supplied v1.1.0 assignment baseline on the canonical downloaded corpus (own rerun only if hashes differ) | 1337 | 2,999,910,400 | 0 (supplied) | Supplied: CE 3.0082439556717873 | Establish matched 3B control CE & benchmarks |
| candidate | Step-conditioned `K = 2` Looped MiniPLE (26 virtual layers, 147.17M params) | 1337 | 2,999,910,400 | TBD (~15.5h est.) | Planned | Primary Track A + secondary Track B comparison |
| ablation | Naive `K = 2` Looped MiniPLE without step conditioning (146.50M params) | 1337 | TBD / 2,999,910,400 | TBD | Planned | Test necessity of per-pass PLE/Norm conditioning |
