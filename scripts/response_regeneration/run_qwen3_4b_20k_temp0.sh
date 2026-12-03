#!/usr/bin/env bash
# Regenerate the 20k PerfectBlend conversations with Qwen3-4B at temperature 0,
# then prepare the Arrow dataset used by training.
#
# Must run inside dspark-qwen34b-train. Default card is NPU 0 (least occupied).
set -euo pipefail

MODEL="${MODEL:-/home/z50062551/weights/Qwen3-4B}"
SRC="${SRC:-/home/z50062551/datasets/open-perfectblend-qwen3-4b-regen-20k.jsonl}"
JSONL_OUT="${JSONL_OUT:-/home/z50062551/datasets/open-perfectblend-qwen3-4b-regen-20k-temp0.jsonl}"
ARROW_OUT="${ARROW_OUT:-/home/z50062551/datasets/perfectblend_qwen3_4b_20k_temp0_processed}"
WORK="${WORK:-/home/z50062551/speculators/output/regen_20k_temp0}"
PORT="${PORT:-8010}"
VLLM_NPUS="${VLLM_NPUS:-0}"
GPU_MEM="${GPU_MEM:-0.65}"
CONCURRENCY="${CONCURRENCY:-64}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
SEQ_LENGTH="${SEQ_LENGTH:-4096}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-16384}"
LIMIT="${LIMIT:-}"
KEEP_SERVER="${KEEP_SERVER:-0}"

cd /home/z50062551/speculators
mkdir -p "$WORK"
VLOG="$WORK/vllm.log"
RLOG="$WORK/regen.log"
PLOG="$WORK/prepare.log"
PIDFILE="$WORK/vllm.pid"

log() { echo "[$(date '+%F %T')] $*"; }

cleanup() {
  if [[ "${KEEP_SERVER}" != "1" && -f "$PIDFILE" ]]; then
    local pid
    pid=$(cat "$PIDFILE" || true)
    if [[ -n "${pid}" ]] && kill -0 "$pid" 2>/dev/null; then
      log "Stopping vLLM pid=$pid"
      kill "$pid" 2>/dev/null || true
      sleep 2
      kill -9 "$pid" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT

vllm_ready() {
  local code
  code=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 2 "http://127.0.0.1:${PORT}/v1/models" || true)
  [[ "$code" == "200" ]]
}

if vllm_ready; then
  log "vLLM already up on :$PORT"
else
  log "Starting Qwen3-4B vLLM on NPU $VLLM_NPUS port $PORT"
  VLLM_CMD=(
    vllm serve "$MODEL"
    --host 127.0.0.1 --port "$PORT" --api-key ""
    --served-model-name Qwen3-4B
    --max-model-len "$VLLM_MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM"
    --max-num-seqs "$CONCURRENCY"
  )
  if [[ "$ENFORCE_EAGER" == "1" ]]; then
    VLLM_CMD+=(--enforce-eager)
  fi
  nohup env \
    ASCEND_RT_VISIBLE_DEVICES="$VLLM_NPUS" \
    OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0 \
    NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
    "${VLLM_CMD[@]}" \
    >"$VLOG" 2>&1 &
  echo $! >"$PIDFILE"
  log "vLLM pid $(cat "$PIDFILE") log=$VLOG"
  for i in $(seq 1 180); do
    if vllm_ready; then
      log "vLLM ready after ~$((i * 5))s"
      break
    fi
    if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      log "vLLM died; last 40 log lines:"
      tail -40 "$VLOG"
      exit 1
    fi
    sleep 5
    if [[ $i -eq 180 ]]; then
      log "vLLM did not become ready; last 40 log lines:"
      tail -40 "$VLOG"
      exit 1
    fi
  done
fi

SAMPLING='{"temperature": 0, "top_p": 1.0, "top_k": -1, "chat_template_kwargs": {"enable_thinking": false}}'
REGEN_ARGS=(
  --input "$SRC"
  --output "$JSONL_OUT"
  --endpoint "http://127.0.0.1:${PORT}/v1/chat/completions"
  --model Qwen3-4B
  --max-tokens "$MAX_TOKENS"
  --concurrency "$CONCURRENCY"
  --sampling-params "$SAMPLING"
  --resume
)
if [[ -n "$LIMIT" ]]; then
  REGEN_ARGS+=(--limit "$LIMIT")
fi

log "Regenerating -> $JSONL_OUT"
python scripts/response_regeneration/regen_sharegpt.py "${REGEN_ARGS[@]}" 2>&1 | tee -a "$RLOG"

if [[ -n "$LIMIT" ]]; then
  log "LIMIT=$LIMIT set; skipping prepare_data"
  exit 0
fi

log "Preparing Arrow dataset -> $ARROW_OUT"
python scripts/prepare_data.py \
  --model "$MODEL" \
  --data "$JSONL_OUT" \
  --output "$ARROW_OUT" \
  --seq-length "$SEQ_LENGTH" \
  --overwrite \
  2>&1 | tee -a "$PLOG"

log "Done. jsonl=$JSONL_OUT arrow=$ARROW_OUT"
