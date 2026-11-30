# Round-2 pilot: what to run on the RTX 3090

**Goal:** finish the evidence that the round-1 pilot is missing. The recipe is the same as Lorenzo's `scripts/pilot.sh`:
- 1,000 steps, 163,840,000 tokens;
- warmup 20, pure L2 500, mix 200, cooldown 300;
- validation every 250 steps.

The model and trainer code are unchanged from round 1.

**Why:**
- Round 1 has one seed and no ablation; `pilot_looped_naive` hit an OOM.
- The rubric gives 25% to analysis and ablation, and `docs/PROTOCOL.md` calls a single seed "preliminary".
- Without measured seed noise, the −0.0142 result can't be called significant.

## What's in the repo for this

| File | Role |
|---|---|
| `scripts/train.sh` | Optional `SEED` env var. The default is still 1337, so the 3B contract and `check_starter.py` are unchanged. |
| `scripts/pilot_round2.sh` | Runs the 6 pilots below in priority order. Skips finished runs, keeps failed attempts and moves on after a failure. Collects the environment and data hashes and packs one small `.tar.gz`. |
| `scripts/summarize_round2.py` | Prints a table plus the key numbers: reproducibility, looping effect per seed, seed noise, ablation and K=3. |

**Checked on CPU (Windows laptop, PyTorch 2.15 CPU):**
- `check_starter.py` passes.
- 47 of 50 unit tests pass. The 3 errors are Windows-only symlink and file-lock issues in the professor's own tests.
- The launcher was dry-run end to end with fake GPU binaries.

It has **not** run on a GPU yet.

## The 6 runs, in priority order

| # | Run | K | Step cond | Seed | Params | Purpose | Est. time |
|---|---|---|---|---|---|---|---|
| 1 | `pilot_control` | 1 | – | 1337 | 146,496,016 | Re-run on this machine; should reproduce 3.770203 | ~45 min |
| 2 | `pilot_looped_cond` | 2 | yes | 1337 | 147,168,336 | Should reproduce 3.756036 | ~65–80 min |
| 3 | `pilot_looped_naive` | 2 | no | 1337 | 146,496,016 | **The ablation**: does the gain come from extra depth or from the per-pass modules? | ~65–80 min |
| 4 | `pilot_control_s1338` | 1 | – | 1338 | 146,496,016 | Seed noise | ~45 min |
| 5 | `pilot_looped_cond_s1338` | 2 | yes | 1338 | 147,168,336 | Paired replicate | ~65–80 min |
| 6 | `pilot_looped_cond_k3` | 3 | yes | 1337 | 147,840,656 | Dose-response: does more looping help more? | ~90–110 min |

All parameter counts were verified on CPU and are inside the 131,846,415–161,145,617 band.

Total: about 7–8 GPU-hours (~$2.5–3 at $0.30/h). Two env vars trim the plan:
- `INCLUDE_K3=0` skips run 6;
- `INCLUDE_SEEDS=0` skips runs 4–5.

## Steps

1. **Rent the same kind of machine as in round 1:**
   - Vast.ai, 1× RTX 3090, On-Demand;
   - Max CUDA ≥ 12.8, Ubuntu 24.04 / Python 3.12;
   - **at least 80 GB container disk** (each run writes up to ~4 GB of `.pt` files).
2. **Clone and install:**
   ```bash
   git clone https://github.com/rauso2341114-ship-it/Mini-PLE-challenge-MLCM.git
   cd Mini-PLE-challenge-MLCM
   bash scripts/install.sh            # includes Lorenzo's CUDA-13 Triton fix
   source .venv/bin/activate
   python3 scripts/check_starter.py
   python -m unittest discover -s tests -v
   python3 scripts/verify_artifacts.py --checkpoints none
   ```
3. **Launch inside tmux.** Vast already opens one, so don't nest another.
   ```bash
   bash scripts/pilot_round2.sh 2>&1 | tee round2_console.log
   ```
   The first run builds `data/pilot_164m` automatically on CPU/network, which takes a while; then training starts. Monitor with `tail -f runs/pilot_*/train.log` and `cat runs/round2_ledger.tsv`.
4. **If it stops** (disconnect, OOM, anything else), relaunch the same command. Finished runs are skipped, and an unfinished one is moved to `*_failed_<time>` and retried.
5. **At the end:**
   - download the file it prints, `round2_results_<time>.tar.gz` (logs, metrics, plots, env and data hashes; no `.pt`);
   - download `round2_console.log` too;
   - then **Destroy** the instance. Don't just Stop it.

## Send back
- `round2_results_*.tar.gz`
- `round2_console.log`
- any error traceback, as text

Or commit them under `team/versione_29-11_con_k3/results_round2/` on the **`dev`** branch (`git checkout dev`). Never commit `.pt` files or data.

## How the results will be read
- **Seed noise** = |control_1338 − control_1337|. The looping effect counts only if it's clearly larger, and both seeds point the same way.
- **Ablation:**
  - naive ≈ cond → the gain comes from the extra depth, and step conditioning adds nothing (still a valid finding);
  - naive clearly worse → step conditioning is doing real work.
- **K=3:**
  - better than K=2 → a dose-response, strong evidence that looping is the cause;
  - not better → K=2 is the sweet spot.
- These results decide the 3B run (`scripts/run_3b_experiment.sh`):
  1. download the corpus with `python scripts/download_data.py`;
  2. the launcher checks its hashes;
  3. the instructor's supplied baseline is the control, so only the looped model is trained (~16–17 h).
