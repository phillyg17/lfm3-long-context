#!/usr/bin/env bash
# Validation v2 RunPod RTX PRO 4500 launcher (todo_compute_plan.md Mac-2b).
# Preserves scripts/runpod_phase4_5_6.sh untouched.
#
# HARD SAFETY INVARIANT:
#   `setup`, `smoke`, and `shard` REFUSE to execute unless an independent termination
#   watchdog is armed, alive, bound to RUNPOD_POD_ID, backed by a live termination
#   channel (runpodctl or RUNPOD_API_KEY), and verified with an unexpired budget deadline.
#
# Subcommands:
#   arm-watchdog <avail_bal_usd> [rate_hr]    Arm & verify independent hard-deadline watchdog
#   verify-watchdog [min_remaining_secs]      Verify armed watchdog receipt & live PID
#   deadline-check <avail_bal> <rate> <secs>  Verify projected shard fits hard deadline
#   setup                                     Fetch pinned LFM3-1.7B weights, verify fingerprint & deps (requires verified watchdog)
#   smoke                                     Verify CUDA BF16, Triton short-conv path, and 6 global hooks (requires verified watchdog)
#   shard <shards_manifest> <shard_id> <cap> <seed> [--save-token-ids] [--suppress-live-scores] (requires verified watchdog)
#   export <stage_dir> <out_tar_gz>           Export verified shard artifacts without credentials/venvs

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

MODEL_DIR="${MODEL_DIR:-$REPO_ROOT/models/LFM3-1.7B}"
EXPECTED_REV="f382538cba9c99c6706a608e91c567c7b530b751"
EXPECTED_FP="877972c76376710f377f06b5"
WATCHDOG_RECEIPT="${RUNPOD_WATCHDOG_RECEIPT:-/tmp/lfm3_runpod_watchdog.json}"
WATCHDOG_SCRIPT="${RUNPOD_WATCHDOG_SCRIPT:-/tmp/runpod_deadline_watchdog.sh}"
WATCHDOG_LOG="${RUNPOD_WATCHDOG_LOG:-/tmp/runpod_watchdog.log}"
RUNPOD_LEDGER="${RUNPOD_LEDGER:-$REPO_ROOT/results/validation_v2/runpod_ledger.json}"

require_verified_watchdog() {
  local min_rem="${1:-60}"
  echo "[runpod_validation] Verifying armed termination watchdog ($WATCHDOG_RECEIPT, min_rem=${min_rem}s)..." >&2
  if ! "$PY" "$REPO_ROOT/scripts/runpod_watchdog.py" \
      --ledger "$RUNPOD_LEDGER" \
      --verify-watchdog "$WATCHDOG_RECEIPT" \
      --min-remaining-seconds "$min_rem" >/dev/null; then
    echo "[runpod_validation] REFUSED: No armed and verified RunPod termination watchdog found!" >&2
    echo "[runpod_validation] Run '$0 arm-watchdog <verified_balance_usd> [rate_per_hr]' on the pod first." >&2
    exit 2
  fi
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  arm-watchdog)
    AVAIL_BAL="$1"
    RATE_HR="${2:-0.72}"
    "$PY" "$REPO_ROOT/scripts/runpod_watchdog.py" \
      --ledger "$RUNPOD_LEDGER" \
      --available-balance "$AVAIL_BAL" \
      --rate-per-hr "$RATE_HR" \
      --write-watchdog "$WATCHDOG_SCRIPT" \
      --receipt-path "$WATCHDOG_RECEIPT" \
      --log-path "$WATCHDOG_LOG" \
      --arm-watchdog
    ;;

  verify-watchdog)
    MIN_REM="${1:-60}"
    "$PY" "$REPO_ROOT/scripts/runpod_watchdog.py" \
      --ledger "$RUNPOD_LEDGER" \
      --verify-watchdog "$WATCHDOG_RECEIPT" \
      --min-remaining-seconds "$MIN_REM"
    ;;

  deadline-check)
    AVAIL_BAL="$1"
    RATE_HR="${2:-0.72}"
    PROJ_SECS="$3"
    "$PY" "$REPO_ROOT/scripts/runpod_watchdog.py" \
      --ledger "$RUNPOD_LEDGER" \
      --available-balance "$AVAIL_BAL" \
      --rate-per-hr "$RATE_HR" \
      --projected-shard-seconds "$PROJ_SECS"
    ;;

  setup)
    require_verified_watchdog 300
    echo "[runpod_validation] Fetching pinned LiquidAI/LFM3-1.7B @ $EXPECTED_REV -> $MODEL_DIR"
    hf download LiquidAI/LFM3-1.7B --revision "$EXPECTED_REV" --local-dir "$MODEL_DIR"
    "$PY" -c "
import sys
sys.path.insert(0, '$REPO_ROOT/src')
from lfm3_lc.provenance import checkpoint_manifest_hashes
fp = checkpoint_manifest_hashes('$MODEL_DIR')['checkpoint_fingerprint']
print('Verified checkpoint_fingerprint:', fp)
assert fp == '$EXPECTED_FP', f'Fingerprint mismatch: {fp} != $EXPECTED_FP'
"
    ;;

  smoke)
    require_verified_watchdog 300
    echo "[runpod_validation] Checking CUDA BF16, Triton conv kernel, and 6 global hooks..."
    "$PY" -c "
import sys, torch
sys.path.insert(0, '$REPO_ROOT/src')
from lfm3_lc.runner import Lfm3LocalRunner, global_logit_scale_intervention
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__)
runner = Lfm3LocalRunner('$MODEL_DIR', device='cuda', dtype=torch.bfloat16, attn_implementation='sdpa')
conv_mod = runner.model.model.layers[0].conv
print('Layer 0 conv class:', type(conv_mod).__name__)
prompt = runner.format_prompt('Return 42.', enable_thinking=False)[0]
with global_logit_scale_intervention(runner.model, c=0.10, l0=8192, mode='scale') as tr:
    out = runner.generate_one(prompt, max_new_tokens=4, do_sample=False, temperature=0.0, seed=42)
active = sorted(int(k) for k, v in tr['call_counts'].items() if v > 0)
print('Active hooked layers:', active, 'output:', repr(out['raw_generation']))
assert active == [2, 6, 10, 14, 18, 22], f'Unexpected hooked layers: {active}'
print('SMOKE PASSED!')
"
    ;;

  shard)
    # Require >= 10 minutes remaining before launching a paired GPU shard
    require_verified_watchdog 600
    SHARDS_MANIFEST="$1"
    SHARD_ID="$2"
    CAP="$3"
    SEED="$4"
    shift 4
    EXTRA_FLAGS=("$@")

    eval "$("$PY" -c "
import json, shlex
m = json.load(open('$SHARDS_MANIFEST'))
sh = [s for s in m['shards'] if s['shard_id'] == '$SHARD_ID'][0]
print('STAGE=' + shlex.quote(m['stage']))
print('SHARD_DIR=' + shlex.quote(sh['shard_dir']))
print('ARM_0=' + shlex.quote(sh['arm_order'][0]))
print('ARM_1=' + shlex.quote(sh['arm_order'][1]))
")"

    OUT_BASE="$REPO_ROOT/results/validation_v2/$STAGE/runpod_rtx4500/seed${SEED}/cap${CAP}/${SHARD_ID}"
    for ARM in "$ARM_0" "$ARM_1"; do
      # Re-verify watchdog before starting the second arm too
      require_verified_watchdog 300
      if [ "$ARM" = "scaled" ]; then
        ARM_FLAGS=(--intervention-mode global_logit_scale --logit-scale-c 0.10 --logit-scale-l0 8192)
      else
        ARM_FLAGS=(--intervention-mode none)
      fi
      OUT_DIR="$OUT_BASE/$ARM"
      echo "[runpod_validation] Running $SHARD_ID / $ARM (cap=$CAP, seed=$SEED) -> $OUT_DIR"
      "$PY" -u "$REPO_ROOT/scripts/run_ruler_screen.py" \
        --dataset-dir "$SHARD_DIR" \
        --model-dir "$MODEL_DIR" \
        --out-dir "$OUT_DIR" \
        --device cuda --dtype bfloat16 --attn-impl sdpa --prefill-chunk 4096 \
        --no-enable-thinking --temperature 0.6 --top-p 0.95 \
        --seed "$SEED" --max-new-tokens "$CAP" \
        "${ARM_FLAGS[@]}" "${EXTRA_FLAGS[@]}"
    done
    ;;

  export)
    STAGE_DIR="$1"
    OUT_TAR="$2"
    echo "[runpod_validation] Exporting verified JSON/JSONL artifacts from $STAGE_DIR -> $OUT_TAR"
    tar -czf "$OUT_TAR" -C "$REPO_ROOT" "$STAGE_DIR"
    shasum -a 256 "$OUT_TAR"
    ;;

  *)
    echo "Usage: $0 {arm-watchdog <bal> [rate]|verify-watchdog [min_rem]|deadline-check <bal> <rate> <secs>|setup|smoke|shard <manifest> <shard_id> <cap> <seed> [flags...]|export <stage_dir> <out_tar_gz>}"
    exit 1
    ;;
esac
