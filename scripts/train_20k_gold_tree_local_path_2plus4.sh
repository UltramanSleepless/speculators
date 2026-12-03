#!/usr/bin/env bash
# 20k gold-tree first-miss wide local + conditional path.
# Gold spine = argmax(target logits), truncated at first data disagree.
# L = mean_miss [exp(-d*/γ) (L_local_wide + λ L_path * 1[local in k])]
# TRPO anchors: randperm 128 from the 256 backbone blocks.
# 2+4: vLLM 1,2 ; train 3,4,5,6. NPU 0 is held by sim_platform.
# Must run inside dspark-qwen34b-train.
set -euo pipefail

OUT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_argmaxgold_a128"
DATA_PATH="/home/z50062551/datasets/perfectblend_qwen3_4b_20k_processed"
MODEL="/home/z50062551/weights/Qwen3-4B"
FROM_PRETRAINED="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
VLLM_NPUS="${VLLM_NPUS:-1,2}"
TRAIN_NPUS="${TRAIN_NPUS:-3,4,5,6}"
NUM_TRAIN_NPUS="${NUM_TRAIN_NPUS:-4}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_PIDFILE="$OUT/logs/vllm.pid"
STAMP="$OUT/logs/launched.stamp"

mkdir -p "$OUT/logs" "$OUT/checkpoints"
MON_LOG="$OUT/logs/launch_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON_LOG" 2>&1
echo $$ >"$OUT/logs/launch.pid"

log() { echo "[$(date '+%F %T')] $*"; }

vllm_ready() {
  local code
  code=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 2 "http://localhost:${VLLM_PORT}/v1/models" || true)
  [[ "$code" == "200" ]]
}

start_vllm() {
  if vllm_ready; then
    log "vLLM already up on :$VLLM_PORT"
    return 0
  fi
  local vlog="$OUT/logs/vllm_$(date +%Y%m%d_%H%M%S).log"
  log "Starting vLLM on NPU $VLLM_NPUS -> $vlog"
  nohup env \
    ASCEND_RT_VISIBLE_DEVICES="$VLLM_NPUS" \
    OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0 \
    NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
    bash -lc "cd /home/z50062551/speculators && python scripts/launch_vllm.py '$MODEL' --target-layer-ids 1 9 17 25 33 -- --port '$VLLM_PORT' --data-parallel-size 2 --enforce-eager" \
    >"$vlog" 2>&1 &
  echo $! >"$VLLM_PIDFILE"
  log "vLLM pid $(cat "$VLLM_PIDFILE") log=$vlog"
  local i
  for i in $(seq 1 180); do
    if vllm_ready; then
      log "vLLM ready after ~$((i * 10))s"
      return 0
    fi
    sleep 10
  done
  log "ERROR: vLLM did not become ready; see $vlog"
  exit 1
}

start_train() {
  if [[ -f "$STAMP" ]]; then
    log "ERROR: stamp exists $STAMP ; refusing double launch"
    exit 1
  fi
  local tlog="$OUT/logs/trpo_$(date +%Y%m%d_%H%M%S).log"
  local pidfile="$OUT/logs/trpo.pid"
  log "Starting 20k gold-tree listwise on NPU $TRAIN_NPUS -> $tlog"
  cd /home/z50062551/speculators
  nohup env \
    ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" \
    OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0 \
    NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
    torchrun --standalone --nproc_per_node "$NUM_TRAIN_NPUS" --master_port 29508 \
      scripts/train_trpo.py \
      --trpo-mode gold-tree \
      --verifier-name-or-path "$MODEL" \
      --data-path "$DATA_PATH" \
      --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
      --save-path "$OUT/checkpoints" \
      --log-dir "$OUT/logs" \
      --epochs 5 \
      --lr 3e-5 \
      --optimizer adamw \
      --scheduler-type cosine \
      --scheduler-warmup-steps 500 \
      --logger tensorboard \
      --total-seq-len 2048 \
      --speculator-type dspark \
      --from-pretrained "$FROM_PRETRAINED" \
      --block-size 7 \
      --max-anchors 256 \
      --max-trpo-anchors 128 \
      --tree-top-k 4 \
      --tree-max-nodes 32 \
      --tree-pack-mode leaf-up \
      --dspark-omega 0.0 \
      --dflash-decay-gamma 4.0 \
      --path-lambda 1.0 \
      --first-miss-alpha 1.0 \
      --checkpoint-freq 0.5 \
      --max-steps 0 \
      --draft-attn-impl sdpa \
      --target-layer-ids 1 9 17 25 33 \
      --markov-rank 256 \
      --markov-head-type vanilla \
      --no-enable-confidence-head \
      --loss-fn '{"ce": 0.1, "tv": 0.9}' \
      --on-missing generate \
      --on-generate delete \
      --request-timeout 120 \
      --num-workers 2 \
    >"$tlog" 2>&1 &
  echo $! >"$pidfile"
  {
    echo "time=$(date '+%F %T')"
    echo "train_pid=$(cat "$pidfile")"
    echo "vllm_pid=$(cat "$VLLM_PIDFILE" 2>/dev/null || true)"
    echo "log=$tlog"
    echo "loss=first_miss_wide_local+path"
    echo "gold=target_argmax_truncate_data_disagree"
    echo "diag=rank,miss_reason,per_depth,gold_agree"
    echo "path_lambda=1.0"
    echo "first_miss_alpha=1.0"
    echo "dspark_omega=0.0"
    echo "dflash_decay_gamma=4.0"
    echo "max_trpo_anchors=128"
    echo "tree_max_nodes=32"
    echo "anchor_sample=randperm"
    echo "checkpoint_freq=0.5"
    echo "epochs=5"
    echo "vllm_npus=$VLLM_NPUS"
    echo "train_npus=$TRAIN_NPUS"
  } >"$STAMP"
  log "train torchrun pid $(cat "$pidfile") log=$tlog"
}

log "=== train_20k_gold_tree_listwise_2plus4 start ==="
log "OUT=$OUT DATA=$DATA_PATH argmaxgold omega=0 pack=32 rand128 ckpt=0.5 vLLM=$VLLM_NPUS train=$TRAIN_NPUS"
start_vllm
start_train
log "=== launched ==="
