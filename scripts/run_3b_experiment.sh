#!/usr/bin/env bash
# Full 3B-token (2,999,910,400 tokens) controlled Track A + secondary Track B experiment (v1.1.0 rules).
#
# Control: by default the instructor's supplied assignment baseline (baselines/3b, final CE
#   3.0082439556717873) is the unchanged control. docs/PROTOCOL.md allows this only when all four
#   training-stream SHA256s match baselines/3b/data.sha256, so the hashes are checked first.
#   Set RUN_CONTROL_3B=1 to train our own K=1 control instead (~11 GPU-hours).
# Candidate: step-conditioned K=2 Looped MiniPLE on the identical corpus.
# Set RUN_ABLATION_3B=1 to also run the full 3B unconditioned K=2 ablation.
#
# Get the data first:  python scripts/download_data.py
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
gpu_id="${GPU_ID:-0}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
runs_root="${RUNS_ROOT:-runs}"
run_control_3b="${RUN_CONTROL_3B:-0}"
run_ablation_3b="${RUN_ABLATION_3B:-0}"
target_ce="${TARGET_CE:-3.0082439556717873}"

if [[ "$run_control_3b" != 1 ]]; then
  echo "=== Checking training bytes against the supplied control's canonical hashes ==="
  if ! (cd "$data_dir" && sha256sum --check "$OLDPWD/baselines/3b/data.sha256"); then
    echo "Data hashes do not match baselines/3b/data.sha256: the supplied control is not valid for this corpus." >&2
    echo "Download the canonical corpus (python scripts/download_data.py) or rerun with RUN_CONTROL_3B=1." >&2
    exit 1
  fi
fi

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

if [[ "$run_control_3b" == 1 ]]; then
  run_full_variant "control_3b" 1 1
  compared_dirs=("$runs_root/control_3b")
else
  compared_dirs=("baselines/3b")
fi
run_full_variant "looped_cond_3b" 2 1
compared_dirs+=("$runs_root/looped_cond_3b")
if [[ "$run_ablation_3b" == 1 ]]; then
  run_full_variant "looped_naive_3b" 2 0
  compared_dirs+=("$runs_root/looped_naive_3b")
fi

# loss_plots.py writes losses.png into each run dir, so never pass the immutable baselines/3b.
plot_dirs=("${compared_dirs[@]}")
[[ "$run_control_3b" == 1 ]] || plot_dirs=("${compared_dirs[@]:1}")
"$python_bin" loss_plots.py "${plot_dirs[@]}"
# Note: compare_runs reads the trainer's raw validation log. The official assignment target is the
# frozen evaluator value 3.0082439556717873 (baselines/3b/validation.json); score our final
# checkpoint with scripts/evaluate_loss.py --batch-size 20 for the like-for-like number.
"$python_bin" scripts/compare_runs.py "${compared_dirs[@]}" --plot-out "$runs_root/comparison_3b.png"
