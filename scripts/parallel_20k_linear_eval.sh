#!/usr/bin/env bash
# Parallel linear gsm8k eval for 20k gold-tree step checkpoints.
# 3 workers x 2 NPUs: (0,1) (2,3) (4,5)
set -euo pipefail

CKPT_ROOT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree/checkpoints"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_20k_gold_tree_linear_steps"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
MON_LOG="$EVAL_ROOT/parallel_monitor.log"
QUEUE="$EVAL_ROOT/eval_queue.txt"
LOCK_DIR="$EVAL_ROOT/.queue_locks"

DEVICE_PAIRS=("0,1" "2,3" "4,5")
N_WORKERS=${#DEVICE_PAIRS[@]}

mkdir -p "$EVAL_ROOT" "$LOCK_DIR"
exec >>"$MON_LOG" 2>&1

log() { echo "[$(date '+%F %T')] $*"; }

run_linear_eval() {
  local draft="$1"
  local name="$2"
  local devices="$3"
  local out="$EVAL_ROOT/$name"
  if [[ -f "$out/summary.json" ]] && grep -q '"num_requests": 500' "$out/summary.json"; then
    log "skip $name: summary already complete"
    return 0
  fi
  if [[ ! -f "$draft/model.safetensors" ]]; then
    log "skip $name: missing $draft/model.safetensors"
    return 0
  fi
  mkdir -p "$out/logs"
  local elog="$out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
  log "START $name draft=$draft devices=$devices log=$elog"
  unset ASCEND_RT_VISIBLE_DEVICES
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=1
  cd /home/z50062551/speculators
  set +e
  python scripts/evaluate/dspark_offline_eval.py \
    --verifier-model "$VERIFIER" \
    --draft-model "$draft" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets gsm8k \
    --output-dir "$out" \
    --ascend-devices "$devices" \
    --tree-top-k 1 \
    --max-new-tokens 2048 \
    --temperature 0 \
    --dtype bfloat16 \
    --device npu \
    --enable-thinking false \
    --raw-prompt-mode auto \
    --draft-attn-impl sdpa \
    >"$elog" 2>&1
  local rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    log "FAIL $name rc=$rc (see $elog)"
    return $rc
  fi
  log "DONE $name"
  python3 - "$out/summary.json" <<'PY' || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("  no summary")
    raise SystemExit
data = json.loads(p.read_text())
row = data[0] if isinstance(data, list) else data
print(f"  acc_len={row.get('acceptance_length')} n={row.get('num_requests')}")
PY
}

claim_next() {
  # Atomic-ish claim via mkdir lock + rewrite queue under flock.
  local step=""
  (
    flock -w 30 9 || exit 1
    if [[ ! -s "$QUEUE" ]]; then
      exit 0
    fi
    step=$(head -n 1 "$QUEUE")
    if [[ -n "$step" ]]; then
      tail -n +2 "$QUEUE" >"$QUEUE.tmp"
      mv "$QUEUE.tmp" "$QUEUE"
      echo "$step"
    fi
  ) 9>"$LOCK_DIR/queue.lock"
}

worker() {
  local wid="$1"
  local devices="$2"
  log "worker$wid start devices=$devices"
  while true; do
    local step
    step=$(claim_next || true)
    [[ -n "${step:-}" ]] || break
    run_linear_eval "$CKPT_ROOT/step${step}" "step${step}" "$devices" || true
  done
  log "worker$wid idle/exit"
}

log "parallel monitor start pid=$$ workers=$N_WORKERS"

# Build queue: numeric step dirs ascending, skip already-complete summaries.
: >"$QUEUE"
mapfile -t STEPS < <(
  find "$CKPT_ROOT" -maxdepth 1 -type d -name 'step*' -printf '%f\n' \
    | sed 's/^step//' | sort -n
)
for s in "${STEPS[@]+"${STEPS[@]}"}"; do
  [[ -n "$s" ]] || continue
  out="$EVAL_ROOT/step${s}"
  if [[ -f "$out/summary.json" ]] && grep -q '"num_requests": 500' "$out/summary.json"; then
    log "queue skip step${s}: already done"
    continue
  fi
  if [[ ! -f "$CKPT_ROOT/step${s}/model.safetensors" ]]; then
    log "queue skip step${s}: missing weights"
    continue
  fi
  echo "$s" >>"$QUEUE"
done
log "queue: $(tr '\n' ' ' <"$QUEUE")"

pids=()
for i in "${!DEVICE_PAIRS[@]}"; do
  worker "$i" "${DEVICE_PAIRS[$i]}" &
  pids+=("$!")
  sleep 2
done

rc=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    rc=1
  fi
done

log "all workers finished rc=$rc"
ls -d "$EVAL_ROOT"/step* 2>/dev/null || true
exit "$rc"
