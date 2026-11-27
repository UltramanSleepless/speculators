#!/usr/bin/env bash
# 1124 DeepTree leaf-up-softmax pack. Official DSpark, GSM8K.
# Two 2-card jobs: k=4/16 on NPU 4,5 ; k=4/32 on NPU 6,7.
set -euo pipefail

DRAFT="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_official_dspark_deeptree_leafup_softmax"
PACK_MODE="${PACK_MODE:-leaf-up-softmax}"

run_one() {
  local devices="$1"
  local max_nodes="$2"
  local eval_root="$3"
  mkdir -p "$eval_root/logs"
  local mon="$eval_root/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
  local elog="$eval_root/logs/eval_$(date +%Y%m%d_%H%M%S).log"
  echo "[$(date '+%F %T')] START n=$max_nodes devices=$devices pack=$PACK_MODE log=$elog" | tee -a "$mon"
  unset ASCEND_RT_VISIBLE_DEVICES
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=1
  cd /home/z50062551/speculators
  set +e
  python scripts/evaluate/dspark_deeptree_eval.py \
    --verifier-model "$VERIFIER" \
    --draft-model "$DRAFT" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets gsm8k \
    --output-dir "$eval_root" \
    --ascend-devices "$devices" \
    --tree-top-k 4 \
    --tree-max-nodes "$max_nodes" \
    --tree-pack-mode "$PACK_MODE" \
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
  echo "[$(date '+%F %T')] DONE n=$max_nodes rc=$rc" | tee -a "$mon"
  if [[ -f "$eval_root/summary.json" ]]; then
    python3 - "$eval_root/summary.json" <<'PY' | tee -a "$mon"
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = json.loads(p.read_text())
row = data[0] if isinstance(data, list) else data
print(
    f"  acc_len={row.get('acceptance_length')} "
    f"n={row.get('num_requests')} "
    f"draft_len={row.get('draft_length')} "
    f"tok/s={row.get('output_tokens_per_second')}"
)
PY
  fi
  return "$rc"
}

mkdir -p "$ROOT"
run_one "4,5" 16 "$ROOT/k4_n16" &
pid16=$!
run_one "6,7" 32 "$ROOT/k4_n32" &
pid32=$!
wait "$pid16"
rc16=$?
wait "$pid32"
rc32=$?
echo "[$(date '+%F %T')] n16 rc=$rc16 n32 rc=$rc32"
exit $(( rc16 != 0 || rc32 != 0 ))
