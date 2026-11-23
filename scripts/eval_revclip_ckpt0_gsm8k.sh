#!/usr/bin/env bash
# Serial gsm8k eval of 20k e5 cosine revclip checkpoint 0 on NPU 0,7.
# 1) linear chain  2) DeepTree k=4 / 16
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip/checkpoints/0"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_e5_cosine_revclip_ckpt0_gsm8k"
DEVICES="0,7"

mkdir -p "$EVAL_ROOT"
MON="$EVAL_ROOT/monitor.log"
exec >>"$MON" 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

run_one() {
  local mode="$1"
  local script="$2"
  local extra="$3"
  local out="$EVAL_ROOT/$mode"
  if [[ -f "$out/summary.json" ]] && grep -q '"num_requests": 500' "$out/summary.json"; then
    log "skip $mode: summary already complete"
    return 0
  fi
  mkdir -p "$out/logs"
  local elog="$out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
  log "START $mode draft=$DRAFT devices=$DEVICES log=$elog"
  unset ASCEND_RT_VISIBLE_DEVICES
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=1
  cd /home/z50062551/speculators
  set +e
  # shellcheck disable=SC2086
  python "$script" \
    --verifier-model "$VERIFIER" \
    --draft-model "$DRAFT" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets gsm8k \
    --output-dir "$out" \
    --ascend-devices "$DEVICES" \
    $extra \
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
    log "FAIL $mode rc=$rc (see $elog)"
    return $rc
  fi
  log "DONE $mode"
  python3 - "$out/summary.json" <<'PY' || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("  no summary")
    raise SystemExit
data = json.loads(p.read_text())
row = data[0] if isinstance(data, list) else data
print(
    f"  acc_len={row.get('acceptance_length')} "
    f"draft_len={row.get('draft_length')} "
    f"n={row.get('num_requests')}"
)
PY
}

log "=== revclip ckpt0 gsm8k serial eval on NPU $DEVICES ==="
log "draft=$DRAFT"
run_one linear scripts/evaluate/dspark_offline_eval.py "--tree-top-k 1"
run_one deeptree_k4_n16 scripts/evaluate/dspark_deeptree_eval.py "--tree-top-k 4 --tree-max-nodes 16"
log "=== all done ==="
