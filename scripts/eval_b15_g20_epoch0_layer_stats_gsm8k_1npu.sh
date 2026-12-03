#!/usr/bin/env bash
# Per-depth local-q / path-score / pack-budget=32 diagnostics on epoch0_end.
# Single NPU, GSM8K, origtree k=4 N=32 block_size=15.
# Must run inside dspark-qwen34b-train.
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_b15_g20_3ep/checkpoints/epoch0_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_layer_stats_k4_n32"
DEVICE_ID="${DEVICE_ID:-3}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"

mkdir -p "$EVAL_ROOT/logs"
MON="$EVAL_ROOT/logs/monitor_1npu_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON" 2>&1
echo $$ >"$EVAL_ROOT/logs/eval.pid"
log() { echo "[$(date '+%F %T')] $*"; }

log "=== b15 g20 epoch0_end layer-stats k=4 n=32 gsm8k on NPU $DEVICE_ID samples=$MAX_SAMPLES ==="
log "draft=$DRAFT"
unset ASCEND_RT_VISIBLE_DEVICES
export ASCEND_RT_VISIBLE_DEVICES="$DEVICE_ID"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
cd /home/z50062551/speculators

out="$EVAL_ROOT/gsm8k"
if [[ -f "$out/layer_stats/layer_stats.txt" ]]; then
  log "SKIP gsm8k (layer_stats exists)"
  cat "$out/layer_stats/layer_stats.txt"
  exit 0
fi
mkdir -p "$out/logs"
elog="$out/logs/eval_1npu_$(date +%Y%m%d_%H%M%S).log"
log "START gsm8k device=$DEVICE_ID log=$elog"
set +e
python scripts/evaluate/dspark_tree_layer_stats.py \
  --verifier-model "$VERIFIER" \
  --draft-model "$DRAFT" \
  --datasets-root "$DATASETS_ROOT" \
  --datasets gsm8k \
  --output-dir "$out" \
  --block-size 15 \
  --tree-top-k 4 \
  --tree-max-nodes 32 \
  --max-samples "$MAX_SAMPLES" \
  --max-new-tokens 2048 \
  --temperature 0 \
  --dtype bfloat16 \
  --device npu \
  --enable-thinking false \
  --raw-prompt-mode auto \
  --draft-attn-impl sdpa \
  --skip-artifacts \
  --no-progress \
  >"$elog" 2>&1
rc=$?
set -e
if [[ $rc -ne 0 ]]; then
  log "FAIL gsm8k rc=$rc (see $elog)"
  exit "$rc"
fi
log "DONE gsm8k"
if [[ -f "$out/layer_stats/layer_stats.txt" ]]; then
  cat "$out/layer_stats/layer_stats.txt"
fi
log "=== all done ==="
