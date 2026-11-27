#!/usr/bin/env bash
# Wait until NPUs 3-6 are free (merge50k eval_runner fully exits, including
# the linear pass), then start vLLM on 1,2 and 20k gold-tree TRPO with CE=1.0.
# Must run inside dspark-qwen34b-train.
set -euo pipefail

OUT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip_n32_a64_ce1"
DATA_PATH="/home/z50062551/datasets/perfectblend_qwen3_4b_20k_processed"
MODEL="/home/z50062551/weights/Qwen3-4B"
FROM_PRETRAINED="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
VLLM_LOG_DIR="/home/z50062551/speculators/output/vllm_logs"
VLLM_PIDFILE="$VLLM_LOG_DIR/server.pid"
VLLM_PORT="${VLLM_PORT:-8000}"
STAMP="$OUT/logs/ce1_launched.stamp"

mkdir -p "$OUT/logs" "$OUT/checkpoints" "$VLLM_LOG_DIR"
MON_LOG="$OUT/logs/wait_then_train_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON_LOG" 2>&1
echo $$ >"$OUT/logs/wait_then_train.pid"

log() { echo "[$(date '+%F %T')] $*"; }

eval_runner_alive() {
  pgrep -f '/home/z50062551/train/output/eval_results/eval_runner.sh' >/dev/null 2>&1 && return 0
  pgrep -af 'dspark_offline_eval.py' 2>/dev/null | grep -q 'merge50k_finetune' && return 0
  return 1
}

npu_3456_busy() {
  python3 - <<'PY'
import re, subprocess, sys
try:
    out = subprocess.check_output(["npu-smi", "info"], text=True, errors="ignore")
except Exception as e:
    print(f"npu-smi failed: {e}", file=sys.stderr)
    sys.exit(0)
busy = []
for m in re.finditer(r"\|\s*([3-6])\s+\d+\s+\|\s*(\d+)\s+\|", out):
    busy.append((m.group(1), m.group(2)))
sys.exit(0 if busy else 1)
PY
}

vllm_ready() {
  local code
  code=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 2 "http://localhost:${VLLM_PORT}/v1/models" || true)
  [[ "$code" == "200" ]]
}

wait_for_cards() {
  log "Waiting for eval_runner.sh (tree+linear) to exit and NPUs 3-6 to be empty"
  local n=0
  while true; do
    if eval_runner_alive; then
      n=$((n + 1))
      if (( n % 6 == 1 )); then
        log "eval still running (npu-smi 3-6 busy=$(npu_3456_busy && echo yes || echo no))"
      fi
      sleep 30
      continue
    fi
    log "eval_runner gone; checking NPUs 3-6 empty for 45s"
    sleep 15
    if eval_runner_alive; then
      log "eval_runner came back (likely linear pass); keep waiting"
      continue
    fi
    if npu_3456_busy; then
      log "eval_runner gone but NPUs 3-6 still have processes; wait"
      sleep 30
      continue
    fi
    sleep 30
    if eval_runner_alive || npu_3456_busy; then
      log "cards became busy again during settle; keep waiting"
      continue
    fi
    log "NPUs 3-6 free after settle"
    return 0
  done
}

start_vllm() {
  if vllm_ready; then
    log "vLLM already up on :$VLLM_PORT"
    return 0
  fi
  local vlog="$VLLM_LOG_DIR/server_ce1_$(date +%Y%m%d_%H%M%S).log"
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
  log "Starting 20k gold-tree CE=1.0 on NPU 3,4,5,6 -> $tlog"
  cd /home/z50062551/speculators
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
      --scheduler-warmup-steps 500 \
      --logger tensorboard \
      --total-seq-len 2048 \
      --speculator-type dspark \
      --from-pretrained "$FROM_PRETRAINED" \
      --ref-model-path "$FROM_PRETRAINED" \
      --block-size 7 \
      --max-anchors 256 \
      --max-trpo-anchors 64 \
      --tree-top-k 4 \
      --tree-max-nodes 32 \
      --tree-pack-mode leaf-up \
      --dspark-omega 0.3 \
      --dflash-decay-gamma 4.0 \
      --ppo-clip-eps 0.5 \
      --checkpoint-every-steps 2000 \
      --max-steps 0 \
      --draft-attn-impl sdpa \
      --target-layer-ids 1 9 17 25 33 \
      --markov-rank 256 \
      --markov-head-type vanilla \
      --no-enable-confidence-head \
      --loss-fn '{"ce": 1.0}' \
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
    echo "loss_fn=ce:1.0"
    echo "dspark_omega=0.3"
  } >"$STAMP"
  log "train torchrun pid $(cat "$pidfile") log=$tlog"
}

log "=== wait_npu3456_then_ce1_train start ==="
log "OUT=$OUT DATA=$DATA_PATH loss_fn=ce:1.0 omega=0.3 n32 a64 2+4"
wait_for_cards
start_vllm
start_train
log "=== launched; stamp=$STAMP ==="
