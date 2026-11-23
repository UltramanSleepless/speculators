#!/usr/bin/env bash
# 6 parallel single-NPU evals:
#   epoch1/epoch3/official × (linear | DeepTree k4/n16)
# Each card runs datasets serially: humaneval → mt-bench → swe-bench → aime24
set -euo pipefail

VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_e5_cosine_6way_bench"
CKPT_ROOT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine/checkpoints"
OFFICIAL="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
DATASETS=(humaneval mt-bench swe-bench aime24)

mkdir -p "$EVAL_ROOT/logs"
MON_LOG="$EVAL_ROOT/logs/monitor_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$MON_LOG"; }

run_one_group() {
  local name="$1"
  local draft="$2"
  local mode="$3"   # linear | deeptree
  local device="$4"
  local out="$EVAL_ROOT/$name"
  local group_log="$out/logs/group_$(date +%Y%m%d_%H%M%S).log"
  mkdir -p "$out/logs"

  {
    echo "[$(date '+%F %T')] START name=$name draft=$draft mode=$mode device=$device"
    unset ASCEND_RT_VISIBLE_DEVICES
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=1
    cd /home/z50062551/speculators

    local ds script topk nodes
    for ds in "${DATASETS[@]}"; do
      local ds_out="$out/$ds"
      if [[ -f "$ds_out/summary.json" ]]; then
        echo "[$(date '+%F %T')] SKIP $name/$ds (summary exists)"
        continue
      fi
      mkdir -p "$ds_out/logs"
      local elog="$ds_out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
      if [[ "$mode" == "linear" ]]; then
        script=scripts/evaluate/dspark_offline_eval.py
        topk=1
        nodes=32
      else
        script=scripts/evaluate/dspark_deeptree_eval.py
        topk=4
        nodes=16
      fi
      echo "[$(date '+%F %T')] RUN $name/$ds script=$script topk=$topk nodes=$nodes log=$elog"
      set +e
      python "$script" \
        --verifier-model "$VERIFIER" \
        --draft-model "$draft" \
        --datasets-root "$DATASETS_ROOT" \
        --datasets "$ds" \
        --output-dir "$ds_out" \
        --ascend-devices "$device" \
        --tree-top-k "$topk" \
        --tree-max-nodes "$nodes" \
        --max-new-tokens 2048 \
        --temperature 0 \
        --dtype bfloat16 \
        --device npu \
        --enable-thinking false \
        --raw-prompt-mode auto \
        --draft-attn-impl sdpa \
        >"$elog" 2>&1
      local rc=$?
      set -e
      echo "[$(date '+%F %T')] DONE $name/$ds rc=$rc"
      if [[ $rc -ne 0 ]]; then
        echo "[$(date '+%F %T')] FAIL $name/$ds rc=$rc (see $elog)"
        echo "GROUP_RC=$rc" >>"$group_log"
        return "$rc"
      fi
      if [[ -f "$ds_out/summary.json" ]]; then
        python3 - "$ds_out/summary.json" <<'PY' || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = json.loads(p.read_text())
row = data[0] if isinstance(data, list) else data
print(
    f"  acc_len={row.get('acceptance_length')} "
    f"n={row.get('num_requests')} "
    f"draft_len={row.get('draft_length')} "
    f"tok/s={row.get('output_tokens_per_second')}"
)
PY
      fi
    done
    echo "[$(date '+%F %T')] GROUP_DONE name=$name"
    echo "GROUP_RC=0"
  } >>"$group_log" 2>&1
}

# name | draft | mode | device
declare -a JOBS=(
  "epoch1_linear|$CKPT_ROOT/epoch1_end|linear|0"
  "epoch1_deeptree_k4_n16|$CKPT_ROOT/epoch1_end|deeptree|1"
  "epoch3_linear|$CKPT_ROOT/epoch3_end|linear|2"
  "epoch3_deeptree_k4_n16|$CKPT_ROOT/epoch3_end|deeptree|3"
  "official_linear|$OFFICIAL|linear|4"
  "official_deeptree_k4_n16|$OFFICIAL|deeptree|5"
)

log "Launching ${#JOBS[@]} groups under $EVAL_ROOT"
PIDS=()
for job in "${JOBS[@]}"; do
  IFS='|' read -r name draft mode device <<<"$job"
  log "spawn $name on NPU $device ($mode)"
  run_one_group "$name" "$draft" "$mode" "$device" &
  PIDS+=($!)
  echo $! >"$EVAL_ROOT/logs/${name}.pid"
done

printf "%s\n" "${PIDS[@]}" >"$EVAL_ROOT/logs/all_group_pids.txt"
log "all spawned pids: ${PIDS[*]}"
log "monitor: $MON_LOG"

# Wait and report
fail=0
for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  IFS='|' read -r name _ _ _ <<<"${JOBS[$i]}"
  if wait "$pid"; then
    log "group ok: $name pid=$pid"
  else
    log "group fail: $name pid=$pid"
    fail=1
  fi
done
log "ALL_FINISHED fail=$fail"
exit "$fail"
