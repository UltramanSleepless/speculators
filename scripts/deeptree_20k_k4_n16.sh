#!/usr/bin/env bash
# DeepTree gsm8k eval (tree-top-k 4, tree-max-nodes 16) for distinct 20k gold-tree steps.
# Two workers on idle pairs 0,1 and 2,3. Does not touch NPUs 4-7.
set -euo pipefail

CKPT_ROOT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree/checkpoints"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_20k_gold_tree_deeptree_k4_n16"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
MON_LOG="$EVAL_ROOT/monitor.log"
QUEUE="$EVAL_ROOT/eval_queue.txt"
LOCK_DIR="$EVAL_ROOT/.queue_locks"
DEVICE_PAIRS=("0,1" "2,3")
STEPS=(2000 3000 3500 4000)

mkdir -p "$EVAL_ROOT" "$LOCK_DIR"
exec >>"$MON_LOG" 2>&1

log() { echo "[$(date '+%F %T')] $*"; }

run_deeptree_eval() {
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
  python scripts/evaluate/dspark_deeptree_eval.py \
    --verifier-model "$VERIFIER" \
    --draft-model "$draft" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets gsm8k \
    --output-dir "$out" \
    --ascend-devices "$devices" \
    --tree-top-k 4 \
    --tree-max-nodes 16 \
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
  (
    flock -w 30 9 || exit 1
    if [[ ! -s "$QUEUE" ]]; then
      exit 0
    fi
    local step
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
    run_deeptree_eval "$CKPT_ROOT/step${step}" "step${step}" "$devices" || true
  done
  log "worker$wid idle/exit"
}

log "deeptree monitor start pid=$$ k=4 max_nodes=16"
: >"$QUEUE"
for s in "${STEPS[@]}"; do
  echo "$s" >>"$QUEUE"
done
log "queue: $(tr '\n' ' ' <"$QUEUE")"

pids=()
for i in "${!DEVICE_PAIRS[@]}"; do
  worker "$i" "${DEVICE_PAIRS[$i]}" &
  pids+=("$!")
  sleep 3
done
rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
log "deeptree workers finished rc=$rc"
exit "$rc"
