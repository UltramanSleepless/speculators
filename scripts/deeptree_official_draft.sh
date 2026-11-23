#!/usr/bin/env bash
# DeepTree gsm8k eval of the official DSpark draft (Speculators format).
# k=4, max nodes 16, 2 NPUs.
set -euo pipefail

DRAFT="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
OUT="/home/z50062551/speculators/eval_results/qwen3_4b_official_dspark_deeptree_k4_n16"
DEVICES="${1:-0,1}"

mkdir -p "$OUT/logs"
LOG="$OUT/logs/eval_$(date +%Y%m%d_%H%M%S).log"
echo "[$(date '+%F %T')] START official draft=$DRAFT devices=$DEVICES log=$LOG" | tee -a "$OUT/monitor.log"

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
  --output-dir "$OUT" \
  --ascend-devices "$DEVICES" \
  --tree-top-k 4 \
  --tree-max-nodes 16 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --dtype bfloat16 \
  --device npu \
  --enable-thinking false \
  --raw-prompt-mode auto \
  --draft-attn-impl sdpa \
  >"$LOG" 2>&1
rc=$?
set -e
echo "[$(date '+%F %T')] official deeptree exit rc=$rc" | tee -a "$OUT/monitor.log"
exit "$rc"
