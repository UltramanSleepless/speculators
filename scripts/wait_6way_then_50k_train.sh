#!/usr/bin/env bash
# After e5-cosine 6-way bench finishes, start gold-tree TRPO on 50k (2+4).
# vLLM on NPU 1,2 ; train on NPU 3,4,5,6.
# 5 epochs, cosine LR, warmup 2000, save once per epoch only.
set -euo pipefail

EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_e5_cosine_6way_bench"
OUT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_50k_gold_tree_e5_cosine_wu2k"
DATA_PATH="/home/z50062551/datasets/perfectblend_qwen3_4b_50k_processed"
VLLM_LOG_DIR="/home/z50062551/speculators/output/vllm_logs"
VLLM_PIDFILE="$VLLM_LOG_DIR/server.pid"
VLLM_PORT="${VLLM_PORT:-8000}"
MODEL="/home/z50062551/weights/Qwen3-4B"
FROM_PRETRAINED="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
GROUPS=(
  epoch1_linear
  epoch1_deeptree_k4_n16
  epoch3_linear
  epoch3_deeptree_k4_n16
  official_linear
  official_deeptree_k4_n16
)
DATASETS=(humaneval mt-bench swe-bench aime24)

mkdir -p "$OUT/logs" "$OUT/checkpoints" "$VLLM_LOG_DIR"
MON_LOG="$OUT/logs/wait_then_train_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON_LOG" 2>&1

log() { echo "[$(date '+%F %T')] $*"; }

eval_still_running() {
  pgrep -af 'run_e5_cosine_6way_bench\.sh' >/dev/null 2>&1 && return 0
  pgrep -af 'qwen3_4b_e5_cosine_6way_bench.*(dspark_offline_eval|dspark_deeptree_eval)' >/dev/null 2>&1 && return 0
  # Host + container share the same proc table for docker; also match by output path.
  pgrep -af 'dspark_(offline|deeptree)_eval\.py.*e5_cosine_6way_bench' >/dev/null 2>&1 && return 0
  return 1
}

all_summaries_ready() {
  local g ds
  for g in "${GROUPS[@]}"; do
    for ds in "${DATASETS[@]}"; do
      [[ -f "$EVAL_ROOT/$g/$ds/summary.json" ]] || return 1
    done
  done
  return 0
}

wait_for_eval() {
  log "Waiting for 6-way bench to finish under $EVAL_ROOT"
  local n=0
  while true; do
    if all_summaries_ready; then
      log "All 24 summary.json present"
      break
    fi
    if ! eval_still_running; then
      # Launcher gone: either finished with partial fail, or summaries already done.
      if all_summaries_ready; then
        log "Eval processes gone and summaries complete"
        break
      fi
      log "WARN: eval processes gone but summaries incomplete; waiting 60s once more"
      sleep 60
      if all_summaries_ready; then
        break
      fi
      log "ERROR: eval ended without full summaries; refusing to start train"
      exit 1
    fi
    n=$((n + 1))
    if (( n % 6 == 1 )); then
      local done=0 total=24
      local g ds
      for g in "${GROUPS[@]}"; do
        for ds in "${DATASETS[@]}"; do
          [[ -f "$EVAL_ROOT/$g/$ds/summary.json" ]] && done=$((done + 1))
        done
      done
      log "still waiting ($done/$total summaries)"
    fi
    sleep 60
  done
  # Brief settle so NPU memory is released.
  sleep 30
}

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
  local vlog="$VLLM_LOG_DIR/server_50k_$(date +%Y%m%d_%H%M%S).log"
  log "Starting vLLM on NPU 1,2 -> $vlog"
  nohup env \
    ASCEND_RT_VISIBLE_DEVICES=1,2 \
    OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0 \
    NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
    bash -lc "cd /home/z50062551/speculators && python scripts/launch_vllm.py '$MODEL' --target-layer-ids 1 9 17 25 33 -- --port '$VLLM_PORT' --data-parallel-size 2 --enforce-eager" \
    >"$vlog" 2>&1 &
  echo $! >"$VLLM_PIDFILE"
  log "vLLM pid $(cat "$VLLM_PIDFILE")"

  local i
  for i in $(seq 1 180); do
    if vllm_ready; then
      log "vLLM ready (http 200) after ${i}0s-ish polls"
      return 0
    fi
    sleep 10
  done
  log "ERROR: vLLM did not become ready; see $vlog"
  exit 1
}

start_train() {
  mkdir -p "$OUT/logs" "$OUT/checkpoints"
  local tlog="$OUT/logs/trpo_$(date +%Y%m%d_%H%M%S).log"
  local pidfile="$OUT/logs/trpo.pid"
  log "Starting 50k gold-tree train on NPU 3,4,5,6 -> $tlog"
  nohup env \
    ASCEND_RT_VISIBLE_DEVICES=3,4,5,6 \
    OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0 \
    NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
    torchrun --standalone --nproc_per_node 4 \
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
      --scheduler-warmup-steps 2000 \
      --logger tensorboard \
      --total-seq-len 2048 \
      --speculator-type dspark \
      --from-pretrained "$FROM_PRETRAINED" \
      --ref-model-path "$FROM_PRETRAINED" \
      --block-size 7 \
      --max-anchors 256 \
      --max-trpo-anchors 32 \
      --tree-top-k 4 \
      --tree-max-nodes 16 \
      --tree-pack-mode leaf-up \
      --dspark-omega 0.3 \
      --dflash-decay-gamma 4.0 \
      --checkpoint-every-steps 0 \
      --checkpoint-freq 1 \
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
  log "train torchrun pid $(cat "$pidfile") log=$tlog"
}

cd /home/z50062551/speculators
log "=== wait_6way_then_50k_train start ==="
log "OUT=$OUT DATA=$DATA_PATH warmup=2000 epochs=5 ckpt=every-epoch"
wait_for_eval
start_vllm
start_train
log "=== launched; monitor $MON_LOG ==="
