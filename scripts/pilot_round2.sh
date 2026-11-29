#!/usr/bin/env bash
# Round-2 GPU pilot: the SAME 1,000-step / 163,840,000-token recipe as scripts/pilot.sh
# (warmup 20, pure L2 500, stable mix 200, cooldown 300, validation every 250 steps).
#
# Round 1 measured only pilot_control and pilot_looped_cond with one seed.
# Round 2 adds the evidence the rubric asks for, in priority order:
#   1. pilot_control            K=1, seed 1337  (re-run on this machine: reproducibility check vs 3.770203)
#   2. pilot_looped_cond        K=2 cond, 1337  (reproducibility check vs 3.756036)
#   3. pilot_looped_naive       K=2 no cond     (the ABLATION that never finished in round 1)
#   4. pilot_control_s1338      K=1, seed 1338  (seed noise of the control)
#   5. pilot_looped_cond_s1338  K=2 cond, 1338  (paired replicate of the candidate)
#   6. pilot_looped_cond_k3     K=3 cond, 1337  (dose-response: does more looping help more?)
# Runs that already have final_l3_mix.pt are skipped, so the script can be re-launched
# after an interruption. A failed run is recorded and the script moves on to the next one.
#
# Usage (from the repo root, inside tmux):
#   bash scripts/pilot_round2.sh
# Options (environment variables):
#   INCLUDE_K3=0         skip run 6 (saves ~1.5 GPU-hours)
#   INCLUDE_SEEDS=0      skip runs 4-5
#   GPU_ID=0  PILOT_DATA_DIR=data/pilot_164m  PILOT_RUNS_ROOT=runs
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
gpu_id="${GPU_ID:-0}"
pilot_data_dir="${PILOT_DATA_DIR:-data/pilot_164m}"
runs_root="${PILOT_RUNS_ROOT:-runs}"
include_k3="${INCLUDE_K3:-1}"
include_seeds="${INCLUDE_SEEDS:-1}"

# Identical to scripts/pilot.sh.
stage1_tokens=114688000
decay_tokens=49152000
mix_start_tokens=81920000
warmup_tokens=3276800

mkdir -p "$runs_root"
ledger="$runs_root/round2_ledger.tsv"
[[ -f "$ledger" ]] || printf 'run\tK\tstep_cond\tseed\tstatus\tstart_utc\tend_utc\n' >"$ledger"

run_variant() {
  local name="$1" repeats="$2" step_cond="$3" seed="$4"
  local out_dir="$runs_root/$name"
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
  echo "Launching $name (K=$repeats, step_conditioning=$step_cond, seed=$seed)"
  echo "=================================================================="
  local start end status
  start="$(date -u +%FT%TZ)"
  PYTHON="$python_bin" GPU_ID="$gpu_id" DATA_DIR="$pilot_data_dir" OUT_DIR="$out_dir" \
  STAGE1_TOKENS="$stage1_tokens" DECAY_TOKENS="$decay_tokens" \
  MIX_START_TOKENS="$mix_start_tokens" WARMUP_TOKENS="$warmup_tokens" \
  LOOP_REPEATS="$repeats" LOOP_STEP_CONDITIONING="$step_cond" SEED="$seed" \
    bash scripts/train.sh
  local code=$?
  end="$(date -u +%FT%TZ)"
  status=$([[ $code == 0 ]] && echo complete || echo "failed($code)")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$repeats" "$step_cond" "$seed" "$status" "$start" "$end" >>"$ledger"
  return 0
}

run_variant pilot_control           1 1 1337
run_variant pilot_looped_cond       2 1 1337
run_variant pilot_looped_naive      2 0 1337
if [[ "$include_seeds" == 1 ]]; then
  run_variant pilot_control_s1338     1 1 1338
  run_variant pilot_looped_cond_s1338 2 1 1338
fi
if [[ "$include_k3" == 1 ]]; then
  run_variant pilot_looped_cond_k3    3 1 1337
fi

# ---- Summaries and plots (only for runs that finished) ----
done_dirs=()
for name in pilot_control pilot_looped_cond pilot_looped_naive \
            pilot_control_s1338 pilot_looped_cond_s1338 pilot_looped_cond_k3; do
  [[ -f "$runs_root/$name/final_l3_mix.pt" ]] && done_dirs+=("$runs_root/$name")
done
if (( ${#done_dirs[@]} > 0 )); then
  "$python_bin" loss_plots.py "${done_dirs[@]}" || true
  "$python_bin" scripts/compare_runs.py "${done_dirs[@]}" \
    --plot-out "$runs_root/round2_comparison.png" | tee "$runs_root/round2_comparison.md" || true
  "$python_bin" scripts/summarize_round2.py --runs-root "$runs_root" \
    | tee "$runs_root/round2_summary.md" || true
fi

# ---- Environment and data fingerprints for the report's reproducibility section ----
env_dir="$runs_root/round2_env"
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
archive="round2_results_$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
tar -czf "$archive" \
  --exclude='*.pt' \
  "$runs_root"/pilot_* "$runs_root"/round2_* 2>/dev/null || true
echo
echo "Done. Download this file and send it back:  $PWD/$archive"
echo "Checkpoints (*.pt) were NOT packed. They are optional for the pilot; delete the instance only after downloading what you need."
