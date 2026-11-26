#!/usr/bin/env bash
# Full 3B-token (2,999,910,400 tokens) controlled Track A + secondary Track B experiment:
# 1) Unchanged K=1 Control on reconstructed data/ultrafineweb_3b
# 2) Step-conditioned K=2 Looped MiniPLE Candidate on the identical corpus
# Set RUN_ABLATION_3B=1 to also run the full 3B unconditioned K=2 ablation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
gpu_id="${GPU_ID:-0}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
runs_root="${RUNS_ROOT:-runs}"
run_ablation_3b="${RUN_ABLATION_3B:-0}"
target_ce="${TARGET_CE:-3.0081611946225166}"

run_full_variant() {
  local name="$1"
  local repeats="$2"
  local step_cond="$3"
  local out_dir="$runs_root/$name"

  if [[ -f "$out_dir/final_l3_mix.pt" ]]; then
    echo "=== Skipping $name (already complete at $out_dir/final_l3_mix.pt) ==="
    return 0
  fi

  local resume_args=()
  if [[ -f "$out_dir/latest.pt" ]]; then
    echo "=== Resuming $name from $out_dir/latest.pt ==="
    resume_args=(--resume "$out_dir/latest.pt")
  fi

  echo "=================================================================="
  echo "Launching 3B run: $name (K=$repeats, step_conditioning=$step_cond)"
  echo "=================================================================="
  PYTHON="$python_bin" \
  GPU_ID="$gpu_id" \
  DATA_DIR="$data_dir" \
  OUT_DIR="$out_dir" \
  LOOP_REPEATS="$repeats" \
  LOOP_STEP_CONDITIONING="$step_cond" \
  TARGET_CE="$target_ce" \
    bash scripts/train.sh "${resume_args[@]+"${resume_args[@]}"}"
}

run_full_variant "control_3b" 1 1
run_full_variant "looped_cond_3b" 2 1

compared_dirs=("$runs_root/control_3b" "$runs_root/looped_cond_3b")
if [[ "$run_ablation_3b" == 1 ]]; then
  run_full_variant "looped_naive_3b" 2 0
  compared_dirs+=("$runs_root/looped_naive_3b")
fi

"$python_bin" loss_plots.py "${compared_dirs[@]}"
"$python_bin" scripts/compare_runs.py "${compared_dirs[@]}" --plot-out "$runs_root/comparison_3b.png"
