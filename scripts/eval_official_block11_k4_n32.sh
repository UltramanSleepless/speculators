#!/usr/bin/env bash
# Official DSpark, eval-time block_size=11, tree top-k=4 / max-nodes=32.
# Original-tree on NPU 0-3 ; DeepTree on NPU 4-7. GSM8K only.
set -euo pipefail

DRAFT="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_official_block11_k4_n32"

run_one() {
  local script="$1"
  local devices="$2"
  local eval_root="$3"
  mkdir -p "$eval_root/logs"
  local mon="$eval_root/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
  local elog="$eval_root/logs/eval_$(date +%Y%m%d_%H%M%S).log"
  echo "[$(date '+%F %T')] START script=$script devices=$devices block_size=11 k=4 n=32 log=$elog" | tee -a "$mon"
  unset ASCEND_RT_VISIBLE_DEVICES
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=1
  cd /home/z50062551/speculators
  set +e
  python "$script" \
    --verifier-model "$VERIFIER" \
    --draft-model "$DRAFT" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets gsm8k \
    --output-dir "$eval_root" \
    --ascend-devices "$devices" \
    --tree-top-k 4 \
    --tree-max-nodes 32 \
    --block-size 11 \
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
  echo "[$(date '+%F %T')] DONE script=$script rc=$rc" | tee -a "$mon"
  return "$rc"
}

mkdir -p "$ROOT"
run_one scripts/evaluate/dspark_offline_eval.py "0,1,2,3" "$ROOT/origtree" &
pid_orig=$!
run_one scripts/evaluate/dspark_deeptree_eval.py "4,5,6,7" "$ROOT/deeptree" &
pid_deep=$!
wait "$pid_orig"
rc_orig=$?
wait "$pid_deep"
rc_deep=$?
echo "[$(date '+%F %T')] origtree rc=$rc_orig deeptree rc=$rc_deep"
exit $(( rc_orig != 0 || rc_deep != 0 ))
