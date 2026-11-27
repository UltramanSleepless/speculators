#!/usr/bin/env bash
# Original-tree block_size=11, k=4 / 32. Remaining datasets after GSM8K.
# epoch4_end on NPU 0-3 ; official DSpark on NPU 4-7.
set -euo pipefail

VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
DATASETS=(humaneval mt-bench swe-bench aime24)

run_group() {
  local draft="$1"
  local devices="$2"
  local eval_root="$3"
  local name="$4"
  mkdir -p "$eval_root/logs"
  local mon="$eval_root/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
  {
    echo "[$(date '+%F %T')] START $name devices=$devices block_size=11 k=4 n=32 remaining=${DATASETS[*]}"
    unset ASCEND_RT_VISIBLE_DEVICES
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=1
    cd /home/z50062551/speculators
    for ds in "${DATASETS[@]}"; do
      local out="$eval_root/$ds"
      if [[ -f "$out/summary.json" ]]; then
        echo "[$(date '+%F %T')] SKIP $name $ds (summary exists)"
        continue
      fi
      mkdir -p "$out/logs"
      local elog="$out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
      echo "[$(date '+%F %T')] START $name $ds log=$elog"
      set +e
      python scripts/evaluate/dspark_offline_eval.py \
        --verifier-model "$VERIFIER" \
        --draft-model "$draft" \
        --datasets-root "$DATASETS_ROOT" \
        --datasets "$ds" \
        --output-dir "$out" \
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
      echo "[$(date '+%F %T')] DONE $name $ds rc=$rc"
      if [[ $rc -ne 0 ]]; then
        echo "[$(date '+%F %T')] FAIL $name $ds rc=$rc"
        return "$rc"
      fi
    done
    echo "[$(date '+%F %T')] ALL DONE $name"
  } >>"$mon" 2>&1
}

run_group \
  "/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip/checkpoints/epoch4_end" \
  "0,1,2,3" \
  "/home/z50062551/speculators/eval_results/qwen3_4b_revclip_epoch4_block11_origtree_k4_n32" \
  "revclip_epoch4" &

run_group \
  "/home/z50062551/weights/dspark_qwen3_4b_block7_speculators" \
  "4,5,6,7" \
  "/home/z50062551/speculators/eval_results/qwen3_4b_official_block11_origtree_k4_n32" \
  "official" &

wait
echo "[$(date '+%F %T')] both groups finished"
