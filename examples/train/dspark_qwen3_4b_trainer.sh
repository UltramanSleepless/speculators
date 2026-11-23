#!/bin/bash
# Train DSpark draft for local Qwen3-4B on Ascend (online hidden states).
# Prerequisites: vLLM server already running (dspark_qwen3_4b_server.sh).
# Run inside container: dspark-qwen34b-train
#
# Usage:
#   bash examples/train/dspark_qwen3_4b_trainer.sh

set -euo pipefail
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
# This clone must shadow the container's editable install of /home/z50062551/speculators.
export PYTHONPATH=/home/z50062551/train/src

MODEL="/home/z50062551/weights/Qwen3-4B"
# Speculators-format draft (converted from DeepSpec). Leave empty to train from scratch.
FROM_PRETRAINED="${FROM_PRETRAINED:-/home/z50062551/weights/dspark_qwen3_4b_block7_speculators}"
DATA_PATH="/home/z50062551/datasets/perfectblend_qwen3_4b_5k_processed"
OUTPUT_DIR="${OUTPUT_DIR:-/home/z50062551/train/output/dspark_qwen3_4b_perfectblend_5k}"
VLLM_PORT="${VLLM_PORT:-8000}"

SEQ_LENGTH=4096
EPOCHS="${EPOCHS:-5}"
LR="${LR:-6e-4}"
# Optimizer & LR schedule aligned with the TreeSpark (DeepSpec) recipe:
# pure AdamW (lr used directly, no Muon 10x group), weight decay 0,
# linear warmup over 4% of total steps then cosine decay.
OPTIMIZER="${OPTIMIZER:-adamw}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
SCHEDULER_TYPE="${SCHEDULER_TYPE:-cosine}"
SCHEDULER_WARMUP_RATIO="${SCHEDULER_WARMUP_RATIO:-0.04}"
LOGGER="tensorboard"
# Hidden-state cache policy: cache (keep, reusable) | delete (clean after run).
ON_GENERATE="${ON_GENERATE:-cache}"

SPECULATOR_TYPE="dspark"
BLOCK_SIZE=7
MAX_ANCHORS=512
# Draft decoder depth. ONLY used when FROM_PRETRAINED is empty (train from
# scratch): without --from-pretrained the decoder shape must be defined on
# the CLI. With --from-pretrained the structure comes from the checkpoint's
# config.json instead and --num-layers conflicts with it (the script adds it
# automatically only in from-scratch mode).
NUM_LAYERS="${NUM_LAYERS:-5}"
# Draft attention head dim, from-scratch only. 192 matches the TreeSpark
# sweep finding (a clear training improvement over the verifier-inherited
# 128); set DRAFT_HEAD_DIM=128 to restore the inherited default.
DRAFT_HEAD_DIM="${DRAFT_HEAD_DIM:-192}"
# Full verifier vocab for Qwen3-4B; set lower only if you built a reduced mapping.
DRAFT_VOCAB_SIZE=""
TARGET_LAYER_IDS="1 9 17 25 33"
DRAFT_ATTN_IMPL="sdpa"

MARKOV_RANK=256
MARKOV_HEAD_TYPE="vanilla"
# tv = 1 - sum(min(p,q)) = 0.5 * L1(p,q). Weight 1.8 matches TreeSpark's
# l1_loss_alpha=0.9 (l1 = ||p-q||_1 = 2 * tv) in effective strength.
LOSS_FN='{"ce": 0.1, "tv": 1.8}'
CONFIDENCE_HEAD_ALPHA=1.0

# DSpark tree objectives (dspark_tree), defaults aligned with TreeSpark's
# dspark_qwen3_4b config: survival/rank alphas 0.1/0.1 over 128 subsampled
# anchors. Set an alpha to 0 to disable that objective.
TREE_SURVIVAL_ALPHA="${TREE_SURVIVAL_ALPHA:-0.1}"
TREE_RANK_ALPHA="${TREE_RANK_ALPHA:-0.1}"
TREE_LOSS_NUM_ANCHORS="${TREE_LOSS_NUM_ANCHORS:-128}"
TREE_LOSS_TOP_K="${TREE_LOSS_TOP_K:-4}"
TREE_LOSS_MAX_NODES="${TREE_LOSS_MAX_NODES:-32}"

# Keep vLLM and trainer on disjoint NPUs (server default uses 1,2).
TRAIN_NPUS="${TRAIN_NPUS:-3,4,5,6}"
NUM_TRAIN_NPUS="${NUM_TRAIN_NPUS:-4}"

cd /home/z50062551/train
mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/checkpoints"
LOG_FILE="$OUTPUT_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$OUTPUT_DIR/logs/train.pid"

EXTRA_ARGS=()
if [[ -n "$FROM_PRETRAINED" ]]; then
  EXTRA_ARGS+=(--from-pretrained "$FROM_PRETRAINED")
else
  # From scratch (no dspark weight init): define the draft on the CLI.
  EXTRA_ARGS+=(--num-layers "$NUM_LAYERS" --draft-head-dim "$DRAFT_HEAD_DIM")
fi
if [[ -n "$DRAFT_VOCAB_SIZE" ]]; then
  EXTRA_ARGS+=(--draft-vocab-size "$DRAFT_VOCAB_SIZE")
fi

echo "=== Training DSpark on Ascend NPUs: $TRAIN_NPUS ==="
echo "Log: $LOG_FILE"

nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
  --standalone --nproc_per_node "$NUM_TRAIN_NPUS" \
  scripts/train.py \
  --verifier-name-or-path "$MODEL" \
  --data-path "$DATA_PATH" \
  --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
  --save-path "$OUTPUT_DIR/checkpoints" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --optimizer "$OPTIMIZER" \
  --weight-decay "$WEIGHT_DECAY" \
  --scheduler-type "$SCHEDULER_TYPE" \
  --scheduler-warmup-ratio "$SCHEDULER_WARMUP_RATIO" \
  --logger "$LOGGER" \
  --total-seq-len "$SEQ_LENGTH" \
  --speculator-type "$SPECULATOR_TYPE" \
  --block-size "$BLOCK_SIZE" \
  --max-anchors "$MAX_ANCHORS" \
  --draft-attn-impl "$DRAFT_ATTN_IMPL" \
  --target-layer-ids $TARGET_LAYER_IDS \
  --markov-rank "$MARKOV_RANK" \
  --markov-head-type "$MARKOV_HEAD_TYPE" \
  --enable-confidence-head \
  --confidence-head-with-markov \
  --loss-fn "$LOSS_FN" \
  --confidence-head-alpha "$CONFIDENCE_HEAD_ALPHA" \
  --tree-survival-alpha "$TREE_SURVIVAL_ALPHA" \
  --tree-rank-alpha "$TREE_RANK_ALPHA" \
  --tree-loss-num-anchors "$TREE_LOSS_NUM_ANCHORS" \
  --tree-loss-top-k "$TREE_LOSS_TOP_K" \
  --tree-loss-max-nodes "$TREE_LOSS_MAX_NODES" \
  --on-missing generate \
  --on-generate "$ON_GENERATE" \
  "${EXTRA_ARGS[@]}" \
  > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

echo "PID file: $PID_FILE"
echo "Follow: tail -f $LOG_FILE"
echo "Stop:   kill \$(cat $PID_FILE)"
