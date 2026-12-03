#!/bin/bash
# CE + truncated topk_atom_fkl for TeleChat4-29B (Xing4_0) DSpark on Ascend.
#
# Same 29B cluster layout as trpo_telechat4_29b_gold_tree.sh (2 nodes x 16 NPUs,
# FSDP, remote vLLM) but uses scripts/train.py: no gold-tree, no π_ref, no PPO.
# Draft is the already-trained TeleChat4-29B DSpark (FROM_PRETRAINED).
#
# vs trpo_telechat4_29b_gold_tree.sh
#   KEEP (29B / cluster):
#     MODEL, DATA_PATH, FROM_PRETRAINED, remote VLLM_ENDPOINTS
#     --trust-remote-code  --block-size 15  --mask-token-id 139
#     --target-layer-ids 1 10 19 28 37  --total-seq-len 3072
#     --max-anchors 512  --fsdp-shard  --hidden-states-dtype bfloat16
#     2-node torchrun, warmup-ratio 0.04, request-timeout 300
#   DROP (TRPO-only):
#     train_trpo.py, --trpo-mode, --ref-model-path
#     --max-trpo-anchors, --tree-top-k, --tree-max-nodes, --tree-pack-mode
#     --dspark-omega, --ppo-clip-eps, --max-steps
#   CHANGE (FKL recipe, matching Qwen 20k CE+FKL):
#     --loss-fn '{"ce": 1.0, "topk_atom_fkl": 2.0}'  (no TV)
#     --per-position-loss-weight deep-exp-decay
#     --no-enable-confidence-head and --confidence-head-alpha 0
#       (from_pretrained keeps the official head; alpha=0 zeros the BCE)
#     gamma=20 (block=15, accept_len ~8: flatten so early slots keep weight)
#
# Prerequisites:
#   1. vLLM already serving TeleChat4-29B with
#      --target-layer-ids 1 10 19 28 37 and --trust-remote-code.
#   2. FROM_PRETRAINED is the trained DSpark dir (config.json has
#      hidden_size=3584, block_size=15, mask_token_id=139).
#
# Usage (one shell per node):
#   FROM_PRETRAINED=/path/to/dspark_29b_ckpt \
#     bash examples/train/dspark_telechat4_29b_ce_topk_atom_fkl.sh 0
#   FROM_PRETRAINED=/path/to/dspark_29b_ckpt \
#     bash examples/train/dspark_telechat4_29b_ce_topk_atom_fkl.sh 1

set -euo pipefail

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000
export NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54
export no_proxy="$NO_PROXY"

NODE_RANK="${1:?usage: $0 <node_rank>}"
MASTER_ADDR="${MASTER_ADDR:-10.127.10.195}"
MASTER_PORT="${MASTER_PORT:-8000}"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-16}"
NIC_NAME="${NIC_NAME:-eth0}"
if [[ "${NODE_RANK}" == "0" ]]; then
  LOCAL_IP="${LOCAL_IP:-10.127.10.195}"
elif [[ "${NODE_RANK}" == "1" ]]; then
  LOCAL_IP="${LOCAL_IP:-10.127.10.199}"
else
  echo "node_rank must be 0 or 1, got: ${NODE_RANK}" >&2
  exit 1
fi

# ---- Verifier / data / draft (do not reuse Qwen3-4B paths) ----
MODEL="${MODEL:-/hpfs/nlp/yangzhihao/ckpts/TeleChat4-29B/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
DATA_PATH="${DATA_PATH:-/hpfs/huawei-2607/shangxt/tmpDataTest/arrow_open_perfected_dehup_80w_no_thinking_full_vocab}"
CODE_PATH="${CODE_PATH:-/home/z50062551/speculators}"
OUTPUT_DIR="${OUTPUT_DIR:-/hpfs/huawei-2607/shangxt/Telecom-29B/ce_topk_atom_fkl_bs15_logq}"
FROM_PRETRAINED="${FROM_PRETRAINED:?set FROM_PRETRAINED to the trained TeleChat4-29B DSpark checkpoint directory}"
export PYTHONPATH="${CODE_PATH}/src${PYTHONPATH:+:$PYTHONPATH}"

# Remote vLLM endpoints used by the original 29B DSpark run.
VLLM_ENDPOINTS=(
  "${VLLM_ENDPOINT_0:-http://10.127.10.106:8000/v1}"
  "${VLLM_ENDPOINT_1:-http://10.127.10.143:8000/v1}"
)

SEQ_LENGTH="${SEQ_LENGTH:-3072}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-3e-5}"
OPTIMIZER="${OPTIMIZER:-adamw}"
LOGGER="${LOGGER:-tensorboard}"

BLOCK_SIZE=15
MAX_ANCHORS="${MAX_ANCHORS:-512}"
# block=15, typical accept_len ~8. gamma=20 → slot0≈0.50, slot14=1 (not 7.4×).
# Do not copy Qwen's gamma=4.0 (that would make slot0≈0.03).
DFLASH_DECAY_GAMMA="${DFLASH_DECAY_GAMMA:-20.0}"
TARGET_LAYER_IDS="1 10 19 28 37"
DRAFT_ATTN_IMPL="sdpa"
MASK_TOKEN_ID=139
MARKOV_RANK=256
MARKOV_HEAD_TYPE="${MARKOV_HEAD_TYPE:-vanilla}"
# Override e.g. LOSS_FN='{"ce": 1.0, "topk_atom_fkl": 5.0}'
LOSS_FN="${LOSS_FN:-{\"ce\": 1.0, \"topk_atom_fkl\": 2.0}}"
# from_pretrained ignores --no-enable-confidence-head; zero the BCE term instead.
CONFIDENCE_HEAD_ALPHA="${CONFIDENCE_HEAD_ALPHA:-0.0}"
ON_GENERATE="${ON_GENERATE:-delete}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-300}"
# 0.5 = mid-epoch + epoch-end (two ckpts per epoch: epochN_step* and epochN_end).
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-0.5}"

TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
NUM_TRAIN_NPUS="${NUM_TRAIN_NPUS:-$NPROC_PER_NODE}"

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR/checkpoints"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/train.pid"

export HCCL_IF_IP="${LOCAL_IP}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"

echo "[$(date '+%F %T')] CE+topk_atom_fkl node_rank=${NODE_RANK} local_ip=${LOCAL_IP} master=${MASTER_ADDR}:${MASTER_PORT}"
echo "Draft:   $FROM_PRETRAINED"
echo "Loss:    $LOSS_FN  deep-exp-decay gamma=$DFLASH_DECAY_GAMMA  conf_alpha=$CONFIDENCE_HEAD_ALPHA"
echo "Log:     $LOG_FILE"

cd "$CODE_PATH"

nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${CODE_PATH}/scripts/train.py" \
  --verifier-name-or-path "$MODEL" \
  --trust-remote-code \
  --data-path "$DATA_PATH" \
  --vllm-endpoint "${VLLM_ENDPOINTS[@]}" \
  --save-path "$OUTPUT_DIR/checkpoints" \
  --log-dir "$OUTPUT_DIR/logs" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --optimizer "$OPTIMIZER" \
  --logger "$LOGGER" \
  --total-seq-len "$SEQ_LENGTH" \
  --speculator-type dspark \
  --from-pretrained "$FROM_PRETRAINED" \
  --block-size "$BLOCK_SIZE" \
  --max-anchors "$MAX_ANCHORS" \
  --target-layer-ids $TARGET_LAYER_IDS \
  --draft-attn-impl "$DRAFT_ATTN_IMPL" \
  --mask-token-id "$MASK_TOKEN_ID" \
  --markov-rank "$MARKOV_RANK" \
  --markov-head-type "$MARKOV_HEAD_TYPE" \
  --no-enable-confidence-head \
  --confidence-head-alpha "$CONFIDENCE_HEAD_ALPHA" \
  --loss-fn "$LOSS_FN" \
  --per-position-loss-weight deep-exp-decay \
  --dflash-decay-gamma "$DFLASH_DECAY_GAMMA" \
  --hidden-states-dtype bfloat16 \
  --on-missing generate \
  --on-generate "$ON_GENERATE" \
  --request-timeout "$REQUEST_TIMEOUT" \
  --weight-decay 0.01 \
  --scheduler-type cosine \
  --scheduler-warmup-ratio 0.05 \
  --checkpoint-freq "$CHECKPOINT_FREQ" \
  --fsdp-shard \
  --num-workers 4 \
  --prefetch-factor 4 \
  --log-freq 1 \
  > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "PID file: $PID_FILE"
echo "Follow: tail -f $LOG_FILE"
echo "Stop:   kill \$(cat $PID_FILE)"
