#!/usr/bin/env bash
# Bounded 1,000-step (~163.8M tokens) GPU pilot for Control (K=1), Looped Candidate (K=2),
# and Naive Looped Ablation (K=2 without step conditioning).
# Preserves exact mixture-cycle divisibility and the official 250-step validation grid.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
gpu_id="${GPU_ID:-0}"
pilot_data_dir="${PILOT_DATA_DIR:-data/pilot_164m}"
runs_root="${PILOT_RUNS_ROOT:-runs}"
run_ablation="${RUN_ABLATION:-1}"

# 1,000 total updates * 163,840 tokens/update = 163,840,000 tokens (~1/18th of 3B):
# - Warmup:     20 updates (  3,276,800 tokens)
# - Pure L2:   500 updates ( 81,920,000 tokens)
# - Stable mix:200 updates ( 32,768,000 tokens; 200*4 = 800 microbatches, divisible by 8)
# - Cooldown:  300 updates ( 49,152,000 tokens; 300*4 = 1200 microbatches, divisible by 4)
stage1_tokens=114688000
decay_tokens=49152000
mix_start_tokens=81920000
warmup_tokens=3276800

run_variant() {
  local name="$1"
  local repeats="$2"
  local step_cond="$3"
  local out_dir="$runs_root/$name"

  if [[ -f "$out_dir/final_l3_mix.pt" ]]; then
    echo "=== Skipping $name (already complete at $out_dir/final_l3_mix.pt) ==="
    return 0
  fi

  echo "=================================================================="
  echo "Launching pilot variant: $name (K=$repeats, step_conditioning=$step_cond)"
  echo "=================================================================="
  PYTHON="$python_bin" \
  GPU_ID="$gpu_id" \
  DATA_DIR="$pilot_data_dir" \
  OUT_DIR="$out_dir" \
  STAGE1_TOKENS="$stage1_tokens" \
  DECAY_TOKENS="$decay_tokens" \
  MIX_START_TOKENS="$mix_start_tokens" \
  WARMUP_TOKENS="$warmup_tokens" \
  LOOP_REPEATS="$repeats" \
  LOOP_STEP_CONDITIONING="$step_cond" \
    bash scripts/train.sh
}

run_variant "pilot_control" 1 1
run_variant "pilot_looped_cond" 2 1

compared_dirs=("$runs_root/pilot_control" "$runs_root/pilot_looped_cond")
if [[ "$run_ablation" == 1 ]]; then
  run_variant "pilot_looped_naive" 2 0
  compared_dirs+=("$runs_root/pilot_looped_naive")
fi

"$python_bin" loss_plots.py "${compared_dirs[@]}"
"$python_bin" scripts/compare_runs.py "${compared_dirs[@]}" --plot-out "$runs_root/pilot_comparison.png"
