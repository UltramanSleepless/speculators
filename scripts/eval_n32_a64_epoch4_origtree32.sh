#!/usr/bin/env bash
# n32/a64 gold-tree revclip epoch4_end: original-tree k=4 / 32.
# 4 idle NPUs 4-7. Serial: gsm8k → humaneval → mt-bench → swe-bench → aime24
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip_n32_a64/checkpoints/epoch4_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_revclip_n32_a64_epoch4_origtree_k4_n32"
DEVICES="4,5,6,7"
DATASETS=(gsm8k humaneval mt-bench swe-bench aime24)

mkdir -p "$EVAL_ROOT/logs"
MON="$EVAL_ROOT/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON" 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

log "=== n32/a64 epoch4_end origtree k=4 n=32 on NPU $DEVICES ==="
log "draft=$DRAFT order=${DATASETS[*]}"
unset ASCEND_RT_VISIBLE_DEVICES
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
cd /home/z50062551/speculators

for ds in "${DATASETS[@]}"; do
  out="$EVAL_ROOT/$ds"
  if [[ -f "$out/summary.json" ]]; then
    log "SKIP $ds (summary exists)"
    continue
  fi
  mkdir -p "$out/logs"
  elog="$out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
  log "START $ds log=$elog"
  set +e
  python scripts/evaluate/dspark_offline_eval.py \
    --verifier-model "$VERIFIER" \
    --draft-model "$DRAFT" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets "$ds" \
    --output-dir "$out" \
    --ascend-devices "$DEVICES" \
    --tree-top-k 4 \
    --tree-max-nodes 32 \
    --max-new-tokens 2048 \
    --temperature 0 \
    --dtype bfloat16 \
    --device npu \
    --enable-thinking false \
    --raw-prompt-mode auto \
    --draft-attn-impl sdpa \
    >"$elog" 2>&1
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    log "FAIL $ds rc=$rc (see $elog)"
    exit "$rc"
  fi
  log "DONE $ds"
done
log "=== all done ==="
