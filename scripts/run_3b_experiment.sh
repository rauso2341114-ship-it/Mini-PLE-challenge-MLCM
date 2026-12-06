#!/usr/bin/env bash
# Full 3B-token (2,999,910,400 tokens, 18,310 steps) Track A + secondary Track B experiment (v1.1.0 rules).
#
# Candidate (default, chosen after the round-2 pilot): K=2 NAIVE Looped MiniPLE
#   = blocks 6-13 executed twice, no per-pass step conditioning, 146,496,016 params (same as the control).
#   CANDIDATE=cond trains the step-conditioned K=2 variant (147,168,336 params) instead.
#   RUN_ABLATION_3B=1 also trains the other K=2 variant afterwards (a second ~19 h run).
# Control: by default the instructor's supplied assignment baseline (baselines/3b, frozen-evaluator CE
#   3.0082439556717873). docs/PROTOCOL.md allows this only when all four training-stream SHA256s
#   match baselines/3b/data.sha256, so the hashes are checked first.
#   Set RUN_CONTROL_3B=1 to train our own K=1 control instead (~11 GPU-hours).
# Everything else is the unchanged 3B contract of scripts/train.sh (seed 1337, batch 163,840 tokens,
# WSD schedule, curriculum, sampled -> full softmax).
#
# After training it scores the final checkpoint (and target_checkpoint.pt if reached) with the
# frozen evaluator (scripts/evaluate_loss.py, batch 20 = original geometry). With EVAL_REFERENCE=1
# (default) it also downloads the supplied 3B reference checkpoint and scores it with the SAME
# evaluator on the SAME machine, for a like-for-like comparison (docs/PROTOCOL.md).
# Finally it captures the environment and packs logs/metrics/plots (no .pt) into one archive.
#
# Re-launching the same command resumes an interrupted run from runs/<name>/latest.pt.
#
# Get the data first:  python scripts/download_data.py
# Usage (inside tmux):  bash scripts/run_3b_experiment.sh 2>&1 | tee -a final_3b_console.log
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
gpu_id="${GPU_ID:-0}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
runs_root="${RUNS_ROOT:-runs}"
candidate="${CANDIDATE:-naive}"
run_control_3b="${RUN_CONTROL_3B:-0}"
run_ablation_3b="${RUN_ABLATION_3B:-0}"
eval_reference="${EVAL_REFERENCE:-1}"
target_ce="${TARGET_CE:-3.0082439556717873}"

case "$candidate" in
  naive) cand_name="looped_naive_3b"; cand_cond=0; abl_name="looped_cond_3b"; abl_cond=1 ;;
  cond)  cand_name="looped_cond_3b";  cand_cond=1; abl_name="looped_naive_3b"; abl_cond=0 ;;
  *) echo "CANDIDATE must be naive or cond (got: $candidate)" >&2; exit 2 ;;
esac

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

  if [[ -e "$out_dir/job.lock" ]] && ! flock -n "$out_dir/job.lock" true; then
    echo "A training job is still running in $out_dir (see nvidia-smi / tmux ls). Not touching it." >&2
    exit 1
  fi

  local resume_args=()
  if [[ -f "$out_dir/latest.pt" ]]; then
    echo "=== Resuming $name from $out_dir/latest.pt ==="
    resume_args=(--resume "$out_dir/latest.pt")
  elif [[ -e "$out_dir/metrics.jsonl" ]]; then
    # Interrupted before the first latest.pt (step 1000): nothing to resume, and train.sh
    # refuses to start over a started run. Keep the attempt as evidence and start fresh.
    local kept="${out_dir}_failed_$(date -u +%Y%m%dT%H%M%SZ)"
    echo "=== $name stopped before its first checkpoint; moving it to $kept and starting again ==="
    mv "$out_dir" "$kept"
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
run_full_variant "$cand_name" 2 "$cand_cond"
compared_dirs+=("$runs_root/$cand_name")
if [[ "$run_ablation_3b" == 1 ]]; then
  run_full_variant "$abl_name" 2 "$abl_cond"
  compared_dirs+=("$runs_root/$abl_name")
fi

# loss_plots.py writes losses.png into each run dir, so never pass the immutable baselines/3b.
plot_dirs=("${compared_dirs[@]}")
[[ "$run_control_3b" == 1 ]] || plot_dirs=("${compared_dirs[@]:1}")
"$python_bin" loss_plots.py "${plot_dirs[@]}" || true
# compare_runs reads the trainer's validation log; the official number is the frozen evaluator below.
"$python_bin" scripts/compare_runs.py "${compared_dirs[@]}" --plot-out "$runs_root/comparison_3b.png" \
  | tee "$runs_root/comparison_3b.md" || true

# ---- Official scoring: frozen evaluator, batch 20 (the supplied baseline's geometry) ----
gpu_uuid="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
score() {
  local ckpt="$1" out="$2"
  if [[ -f "$out" ]]; then
    echo "=== Already scored: $out ==="
    return 0
  fi
  echo "=== Scoring $ckpt -> $out ==="
  CUDA_VISIBLE_DEVICES="$gpu_uuid" "$python_bin" scripts/evaluate_loss.py \
    --checkpoint "$ckpt" --data-dir baselines/validation --batch-size 20 --out "$out"
}
for dir in "${compared_dirs[@]}"; do
  [[ "$dir" == baselines/3b ]] && continue
  if ! score "$dir/final_l3_mix.pt" "$dir/validation_final.json"; then
    echo "WARNING: scoring $dir/final_l3_mix.pt failed; rerun this script to retry" >&2
  fi
  if [[ -f "$dir/target_checkpoint.pt" ]] && ! score "$dir/target_checkpoint.pt" "$dir/validation_target.json"; then
    echo "WARNING: scoring $dir/target_checkpoint.pt failed; rerun this script to retry" >&2
  fi
  (cd "$dir" && sha256sum ./*.pt) >"$dir/checkpoints.sha256" || true
done
if [[ "$eval_reference" == 1 && "$run_control_3b" != 1 ]]; then
  # Same evaluator, same machine, same settings for the supplied control (~1.4 GB download).
  if [[ ! -f baselines/3b/final_l3_mix.pt ]]; then
    "$python_bin" scripts/download_checkpoints.py --checkpoint 3b || true
  fi
  if "$python_bin" scripts/verify_artifacts.py --checkpoints 3b; then
    score baselines/3b/final_l3_mix.pt "$runs_root/reference_3b_validation.json" || true
  else
    echo "WARNING: could not download/verify the reference checkpoint; compare against the supplied 3.0082439556717873." >&2
  fi
fi

# ---- Environment for the report's reproducibility section ----
env_dir="$runs_root/final_3b_env"
mkdir -p "$env_dir"
nvidia-smi >"$env_dir/nvidia-smi.txt" 2>&1 || true
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv >"$env_dir/gpu.csv" 2>&1 || true
"$python_bin" -m pip freeze >"$env_dir/pip-freeze.txt" 2>&1 || true
"$python_bin" -c 'import torch,sys; print(sys.version); print("torch", torch.__version__, "cuda", torch.version.cuda)' >"$env_dir/torch.txt" 2>&1 || true
git rev-parse HEAD >"$env_dir/git-head.txt" 2>&1 || true
git status --short >"$env_dir/git-status.txt" 2>&1 || true
(cd "$data_dir" && sha256sum --check "$OLDPWD/baselines/3b/data.sha256") >"$env_dir/data_sha256_check.txt" 2>&1 || true
lscpu >"$env_dir/lscpu.txt" 2>&1 || true
free -g >"$env_dir/free.txt" 2>&1 || true

# ---- One small archive to download (logs, metrics, plots, scores, env; no checkpoints) ----
archive="final_3b_results_$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
pack=()
for dir in "${compared_dirs[@]}"; do [[ "$dir" == baselines/3b ]] || pack+=("$dir"); done
# Failed attempts (logs only) belong in the experiment ledger too.
shopt -s nullglob
pack+=("$runs_root"/*_3b_failed_*)
shopt -u nullglob
tar -czf "$archive" --exclude='*.pt' "${pack[@]}" "$runs_root"/comparison_3b.* "$runs_root"/final_3b_env \
  $( [[ -f "$runs_root/reference_3b_validation.json" ]] && echo "$runs_root/reference_3b_validation.json" ) \
  2>/dev/null || true
echo
echo "Done. Download this archive:  $PWD/$archive"
echo "Also keep the model artifact:  $runs_root/$cand_name/final_l3_mix.pt  (+ checkpoints.sha256)"
