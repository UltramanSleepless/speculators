#!/usr/bin/env bash
# Local Qwen3-4B FKL v2 (after 20k/50k origtree benches):
#   still CE 1.0 + topk_atom_fkl 1.0, no TV, no gold-tree
#   3 epochs (later epochs did not help; MT-Bench dropped)
#   gamma 8 (block=7, slot0≈0.47 vs old gamma=4 slot0≈0.22)
#   confidence-head-alpha 0 (from_pretrained ignores --no-enable-confidence-head)
#   checkpoint every half epoch
# 2+2: vLLM 0,1 ; train 2,7. Must run inside dspark-qwen34b-train.
set -euo pipefail

OUT="/home/z50062551/speculators/output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_g8_3ep"
DATA_PATH="/home/z50062551/datasets/perfectblend_qwen3_4b_20k_processed"
MODEL="/home/z50062551/weights/Qwen3-4B"
FROM_PRETRAINED="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
VLLM_NPUS="${VLLM_NPUS:-0,1}"
TRAIN_NPUS="${TRAIN_NPUS:-2,7}"
NUM_TRAIN_NPUS="${NUM_TRAIN_NPUS:-2}"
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
  local tlog="$OUT/logs/train_$(date +%Y%m%d_%H%M%S).log"
  local pidfile="$OUT/logs/train.pid"
  log "Starting 20k CE+FKL g8 3ep on NPU $TRAIN_NPUS -> $tlog"
  cd /home/z50062551/speculators
  nohup env \
    ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" \
    OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0 \
    NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
    torchrun --standalone --nproc_per_node "$NUM_TRAIN_NPUS" --master_port 29504 \
      scripts/train.py \
      --verifier-name-or-path "$MODEL" \
      --data-path "$DATA_PATH" \
      --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
      --save-path "$OUT/checkpoints" \
      --log-dir "$OUT/logs" \
      --epochs 3 \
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
      --draft-attn-impl sdpa \
      --target-layer-ids 1 9 17 25 33 \
      --markov-rank 256 \
      --markov-head-type vanilla \
      --no-enable-confidence-head \
      --confidence-head-alpha 0.0 \
      --loss-fn '{"ce": 1.0, "topk_atom_fkl": 1.0}' \
      --per-position-loss-weight deep-exp-decay \
      --dflash-decay-gamma 8.0 \
      --checkpoint-freq 0.5 \
      --on-missing generate \
      --on-generate delete \
      --request-timeout 120 \
      --num-workers 2 \
    >"$tlog" 2>&1 &
  echo $! >"$pidfile"
  {
    echo "time=$(date '+%F %T')"
    echo "train_pid=$(cat "$pidfile")"
    echo "log=$tlog"
    echo "loss_fn=ce:1.0,topk_atom_fkl:1.0"
    echo "per_position_loss_weight=deep-exp-decay"
    echo "dflash_decay_gamma=8.0"
    echo "confidence_head_alpha=0.0"
    echo "epochs=3"
    echo "checkpoint_freq=0.5"
    echo "no_tree_ppo=1"
    echo "vllm_npus=$VLLM_NPUS"
    echo "train_npus=$TRAIN_NPUS"
  } >"$STAMP"
  log "train torchrun pid $(cat "$pidfile") log=$tlog"
}

log "=== train_20k_dspark_ce_topk_atom_fkl_g8_3ep start ==="
log "OUT=$OUT ce+fkl:1.0 gamma=8 conf_alpha=0 epochs=3 ckpt=0.5 vLLM=$VLLM_NPUS train=$TRAIN_NPUS"
start_vllm
start_train
log "=== launched ==="
