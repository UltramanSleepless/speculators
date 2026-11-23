#!/usr/bin/env bash
# Wait for the 20k gold-tree run to finish, snapshot every 500-step ckpt
# (training overwrites checkpoints/0), kill train+vLLM, then serial linear
# gsm8k eval of each step snapshot on 2 NPUs.
set -euo pipefail

CKPT_ROOT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree/checkpoints"
TRAIN_DIR="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree"
PIDFILE="$TRAIN_DIR/logs/trpo.pid"
VLLM_PIDFILE="/home/z50062551/speculators/output/vllm_logs/server.pid"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_20k_gold_tree_linear_steps"
MON_LOG="$EVAL_ROOT/monitor.log"
DEVICES="${EVAL_DEVICES:-0,1}"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"

mkdir -p "$EVAL_ROOT" "$CKPT_ROOT"
exec >>"$MON_LOG" 2>&1

log() { echo "[$(date '+%F %T')] $*"; }

latest_train_log() {
  ls -t "$TRAIN_DIR"/logs/trpo_*.log 2>/dev/null | head -1
}

kill_tree() {
  local pid="${1:-}"
  [[ -n "$pid" ]] || return 0
  kill -0 "$pid" 2>/dev/null || return 0
  local kids
  kids=$(ps -eo pid,ppid | awk -v p="$pid" '$2==p {print $1}')
  local k
  for k in $kids; do
    kill_tree "$k"
  done
  kill "$pid" 2>/dev/null || true
}

snapshot_from_zero() {
  local tag="$1"
  local dst="$CKPT_ROOT/$tag"
  local src="$CKPT_ROOT/0"
  if [[ -f "$dst/model.safetensors" ]]; then
    return 0
  fi
  if [[ ! -f "$src/model.safetensors" ]]; then
    log "skip snapshot $tag: $src/model.safetensors missing"
    return 1
  fi
  log "snapshot $src -> $dst (eval weights only)"
  mkdir -p "$dst"
  cp -f "$src/model.safetensors" "$dst/model.safetensors"
  cp -f "$src/config.json" "$dst/config.json" 2>/dev/null || true
  cp -f "$src/config.py" "$dst/config.py" 2>/dev/null || true
  if [[ -f "$src/training_state.json" ]]; then
    cp -f "$src/training_state.json" "$dst/training_state.json"
  fi
  log "snapshot $tag done ($(du -h "$dst/model.safetensors" | awk '{print $1}'))"
}

sync_snapshots() {
  local src="$CKPT_ROOT/0"
  if [[ -f "$src/training_state.json" ]]; then
    local gs
    gs=$(python3 -c "import json; print(json.load(open('$src/training_state.json')).get('global_step',''))" 2>/dev/null || true)
    if [[ "$gs" =~ ^[0-9]+$ ]] && (( gs > 0 )); then
      snapshot_from_zero "step${gs}" || true
    fi
  fi
  local logf
  logf=$(latest_train_log)
  if [[ -n "$logf" ]]; then
    local step
    while read -r step; do
      [[ -n "$step" ]] || continue
      if [[ -f "$CKPT_ROOT/step${step}/model.safetensors" ]]; then
        continue
      fi
      if grep -q "Checkpoint saved to" "$logf" && grep -q "Saving step checkpoint step${step}" "$logf"; then
        snapshot_from_zero "step${step}" || true
      fi
    done < <(grep -oE "Saving step checkpoint step[0-9]+" "$logf" | grep -oE "[0-9]+" | sort -n | uniq)
  fi
}

train_alive() {
  local pid=""
  if [[ -f "$PIDFILE" ]]; then
    pid=$(cat "$PIDFILE" 2>/dev/null || true)
  fi
  # Zombie torchrun/pt_elastic parents still pass kill -0; ignore them.
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    local st
    st=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ' || true)
    if [[ "$st" != Z* ]]; then
      return 0
    fi
  fi
  if ps -eo pid,stat,args | awk '$2 !~ /^Z/ && $0 ~ /[s]cripts\/train_trpo\.py.*perfectblend_20k_gold_tree/ {found=1} END {exit !found}'; then
    return 0
  fi
  return 1
}

train_finished_clean() {
  local logf
  logf=$(latest_train_log)
  [[ -n "$logf" ]] || return 1
  grep -q "Destroyed distributed process group" "$logf"
}

run_linear_eval() {
  local draft="$1"
  local name="$2"
  local out="$EVAL_ROOT/$name"
  if [[ -f "$out/summary.json" ]] && grep -q '"num_requests": 500' "$out/summary.json"; then
    log "skip $name: summary already complete"
    return 0
  fi
  if [[ ! -f "$draft/model.safetensors" ]]; then
    log "skip $name: missing $draft/model.safetensors"
    return 0
  fi
  mkdir -p "$out/logs"
  local elog="$out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
  log "linear eval $name draft=$draft devices=$DEVICES log=$elog"
  unset ASCEND_RT_VISIBLE_DEVICES
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=1
  cd /home/z50062551/speculators
  python scripts/evaluate/dspark_offline_eval.py \
    --verifier-model "$VERIFIER" \
    --draft-model "$draft" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets gsm8k \
    --output-dir "$out" \
    --ascend-devices "$DEVICES" \
    --tree-top-k 1 \
    --max-new-tokens 2048 \
    --temperature 0 \
    --dtype bfloat16 \
    --device npu \
    --enable-thinking false \
    --raw-prompt-mode auto \
    --draft-attn-impl sdpa \
    >"$elog" 2>&1
  log "finished $name"
  python3 - "$out/summary.json" <<'PY' || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("no summary")
    raise SystemExit
data = json.loads(p.read_text())
row = data[0] if isinstance(data, list) else data
print(f"  acc_len={row.get('acceptance_length')} n={row.get('num_requests')}")
PY
}

log "monitor start pid=$$"

# Keep the live 2000 (and any later) snapshot before 0/ is overwritten.
sync_snapshots

log "waiting for training to finish"
while train_alive; do
  sync_snapshots
  sleep 20
done
log "train process gone"
sleep 8
sync_snapshots
if [[ -f "$CKPT_ROOT/0/model.safetensors" ]]; then
  snapshot_from_zero "final" || true
fi

log "killing leftover train / vLLM by pidfile"
if [[ -f "$PIDFILE" ]]; then
  kill_tree "$(cat "$PIDFILE")"
fi
if [[ -f "$VLLM_PIDFILE" ]]; then
  kill_tree "$(cat "$VLLM_PIDFILE")"
fi
sleep 5
# leftover serve parent if pidfile was the bash wrapper
if [[ -f "$VLLM_PIDFILE" ]]; then
  kill_tree "$(cat "$VLLM_PIDFILE")"
fi
sleep 3
log "NPU 0/1 should be free; starting serial linear evals"

mapfile -t STEPS < <(
  find "$CKPT_ROOT" -maxdepth 1 -type d -name 'step*' -printf '%f\n' \
    | sed 's/^step//' | sort -n
)
for s in "${STEPS[@]+"${STEPS[@]}"}"; do
  [[ -n "$s" ]] || continue
  run_linear_eval "$CKPT_ROOT/step${s}" "step${s}"
done
if [[ -f "$CKPT_ROOT/final/model.safetensors" ]]; then
  run_linear_eval "$CKPT_ROOT/final" "final"
elif [[ -f "$CKPT_ROOT/0/model.safetensors" ]]; then
  run_linear_eval "$CKPT_ROOT/0" "epoch_end"
fi

log "all linear evals done"
ls -d "$EVAL_ROOT"/step* "$EVAL_ROOT"/final "$EVAL_ROOT"/epoch_end 2>/dev/null || true
