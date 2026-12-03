#!/usr/bin/env bash
# Bigram pilot: does a hashed bigram embedding help the looped model?
# Same 1,000-step / 163,840,000-token recipe as scripts/pilot.sh and the round-2 pilot
# (warmup 20, pure L2 500, stable mix 200, cooldown 300, validation every 250 steps).
#
# Base model: Looped MiniPLE K=2 naive (the recommended 3B candidate, 146,496,016 params).
# Every comparison is PAIRED: same seed, same machine, same data order; the only
# difference is the bigram table (BIGRAM_BUCKETS=98304, BIGRAM_DIM=128, +12,664,832 params).
# The bigram modules are initialized from a private RNG after the base model and their
# output projection starts at zero, so with the same seed both arms start from the same
# weights and the same function (tests/test_bigram.py checks this).
#
# Runs, in priority order:
#   1. pilot_loop_naive                 K=2 naive, no bigram, seed 1337  (paired baseline)
#   2. pilot_loop_naive_bigram          K=2 naive + bigram,   seed 1337
#   3. pilot_loop_naive_s1338           K=2 naive, no bigram, seed 1338  (also the missing naive replicate)
#   4. pilot_loop_naive_bigram_s1338    K=2 naive + bigram,   seed 1338
#   5. pilot_loop_naive_unigram         K=2 naive + UNIGRAM table, seed 1337 (ablation, same param count:
#                                       is the gain from the previous-token context or just from extra params?)
#   optional (INCLUDE_K1=1):
#   6. pilot_control                    K=1, no bigram, seed 1337
#   7. pilot_control_bigram             K=1 + bigram,   seed 1337  (does the bigram add to the loop or replace it?)
# Finished runs (final_l3_mix.pt present) are skipped, so the script can be re-launched.
# A failed run is kept as <name>_failed_<UTC> and the script moves on.
#
# Usage (from the repo root, inside tmux):
#   bash scripts/pilot_bigram.sh 2>&1 | tee bigram_console.log
# Options (environment variables):
#   INCLUDE_SEEDS=0      skip runs 3-4
#   INCLUDE_UNIGRAM=0    skip run 5
#   INCLUDE_K1=1         add runs 6-7 (~1.5 GPU-hours more)
#   GPU_ID=0  PILOT_DATA_DIR=data/pilot_164m  PILOT_RUNS_ROOT=runs
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
gpu_id="${GPU_ID:-0}"
pilot_data_dir="${PILOT_DATA_DIR:-data/pilot_164m}"
runs_root="${PILOT_RUNS_ROOT:-runs}"
include_seeds="${INCLUDE_SEEDS:-1}"
include_unigram="${INCLUDE_UNIGRAM:-1}"
include_k1="${INCLUDE_K1:-0}"

# Identical to scripts/pilot.sh.
stage1_tokens=114688000
decay_tokens=49152000
mix_start_tokens=81920000
warmup_tokens=3276800

# Bigram table: 98,304 x 128 + projection 128 -> 640 = 12,664,832 params.
# Unigram ablation: 32,768 x 384 + 384 -> 640 = 12,828,672 params (same table size).
bigram_buckets=98304
bigram_dim=128
unigram_buckets=32768
unigram_dim=384

mkdir -p "$runs_root"
ledger="$runs_root/bigram_ledger.tsv"
[[ -f "$ledger" ]] || printf 'run\tK\tstep_cond\tseed\tbigram\tstatus\tstart_utc\tend_utc\n' >"$ledger"

# run_variant NAME K STEP_COND SEED TABLE   (TABLE = none | bigram | unigram)
run_variant() {
  local name="$1" repeats="$2" step_cond="$3" seed="$4" table="$5"
  local out_dir="$runs_root/$name"
  local buckets=0 dim=128 mode=bigram
  case "$table" in
    bigram)  buckets="$bigram_buckets";  dim="$bigram_dim";  mode=bigram ;;
    unigram) buckets="$unigram_buckets"; dim="$unigram_dim"; mode=unigram ;;
    none) ;;
    *) echo "unknown table $table" >&2; return 0 ;;
  esac
  if [[ -f "$out_dir/final_l3_mix.pt" ]]; then
    echo "=== Skipping $name (already complete) ==="
    return 0
  fi
  if [[ -e "$out_dir/metrics.jsonl" ]]; then
    # train.sh refuses to overwrite a started run. Keep the failed attempt as evidence.
    local kept="${out_dir}_failed_$(date -u +%Y%m%dT%H%M%SZ)"
    echo "=== $name has an incomplete earlier attempt; moving it to $kept ==="
    mv "$out_dir" "$kept"
  fi
  echo "=================================================================="
  echo "Launching $name (K=$repeats, step_conditioning=$step_cond, seed=$seed, table=$table)"
  echo "=================================================================="
  local start end status
  start="$(date -u +%FT%TZ)"
  PYTHON="$python_bin" GPU_ID="$gpu_id" DATA_DIR="$pilot_data_dir" OUT_DIR="$out_dir" \
  STAGE1_TOKENS="$stage1_tokens" DECAY_TOKENS="$decay_tokens" \
  MIX_START_TOKENS="$mix_start_tokens" WARMUP_TOKENS="$warmup_tokens" \
  LOOP_REPEATS="$repeats" LOOP_STEP_CONDITIONING="$step_cond" SEED="$seed" \
  BIGRAM_BUCKETS="$buckets" BIGRAM_DIM="$dim" BIGRAM_MODE="$mode" \
    bash scripts/train.sh
  local code=$?
  end="$(date -u +%FT%TZ)"
  status=$([[ $code == 0 ]] && echo complete || echo "failed($code)")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$repeats" "$step_cond" "$seed" "$table" "$status" "$start" "$end" >>"$ledger"
  return 0
}

run_variant pilot_loop_naive              2 0 1337 none
run_variant pilot_loop_naive_bigram       2 0 1337 bigram
if [[ "$include_seeds" == 1 ]]; then
  run_variant pilot_loop_naive_s1338        2 0 1338 none
  run_variant pilot_loop_naive_bigram_s1338 2 0 1338 bigram
fi
if [[ "$include_unigram" == 1 ]]; then
  run_variant pilot_loop_naive_unigram      2 0 1337 unigram
fi
if [[ "$include_k1" == 1 ]]; then
  run_variant pilot_control                 1 1 1337 none
  run_variant pilot_control_bigram          1 1 1337 bigram
fi

# ---- Summaries and plots (only for runs that finished) ----
all_runs=(pilot_loop_naive pilot_loop_naive_bigram pilot_loop_naive_s1338 pilot_loop_naive_bigram_s1338
          pilot_loop_naive_unigram pilot_control pilot_control_bigram)
done_dirs=()
for name in "${all_runs[@]}"; do
  [[ -f "$runs_root/$name/final_l3_mix.pt" ]] && done_dirs+=("$runs_root/$name")
done
if (( ${#done_dirs[@]} > 0 )); then
  "$python_bin" loss_plots.py "${done_dirs[@]}" || true
  "$python_bin" scripts/compare_runs.py "${done_dirs[@]}" \
    --plot-out "$runs_root/bigram_comparison.png" | tee "$runs_root/bigram_comparison.md" || true
  "$python_bin" scripts/summarize_bigram.py --runs-root "$runs_root" \
    | tee "$runs_root/bigram_summary.md" || true
fi

# ---- Environment and data fingerprints for the report's reproducibility section ----
env_dir="$runs_root/bigram_env"
mkdir -p "$env_dir"
nvidia-smi >"$env_dir/nvidia-smi.txt" 2>&1 || true
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv >"$env_dir/gpu.csv" 2>&1 || true
"$python_bin" -m pip freeze >"$env_dir/pip-freeze.txt" 2>&1 || true
"$python_bin" -c 'import torch,sys; print(sys.version); print("torch", torch.__version__, "cuda", torch.version.cuda)' >"$env_dir/torch.txt" 2>&1 || true
git rev-parse HEAD >"$env_dir/git-head.txt" 2>&1 || true
git status --short >"$env_dir/git-status.txt" 2>&1 || true
(cd "$pilot_data_dir" && sha256sum ./*.bin metadata.json) >"$env_dir/pilot_data_sha256.txt" 2>&1 || true
lscpu >"$env_dir/lscpu.txt" 2>&1 || true
free -g >"$env_dir/free.txt" 2>&1 || true

# ---- One small archive to download (logs + plots + env; no 1.4 GB checkpoints) ----
archive="bigram_results_$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
tar -czf "$archive" \
  --exclude='*.pt' \
  "$runs_root"/pilot_* "$runs_root"/bigram_* 2>/dev/null || true
echo
echo "Done. Download this file and send it back:  $PWD/$archive"
echo "Checkpoints (*.pt) were NOT packed. Delete the instance only after downloading what you need."
