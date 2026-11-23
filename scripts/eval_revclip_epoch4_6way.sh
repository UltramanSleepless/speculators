#!/usr/bin/env bash
# Last revclip ckpt (epoch4_end):
#   NPU 0,1  serial linear  on humaneval / mt-bench / swe-bench / aime24
#   NPU 2,3  serial DeepTree k=4 n=32 on the same boards
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip/checkpoints/epoch4_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_e5_cosine_revclip_epoch4_6way"
DATASETS=(humaneval mt-bench swe-bench aime24)

mkdir -p "$EVAL_ROOT/logs"
MON="$EVAL_ROOT/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$MON"; }

run_group() {
  local name="$1"
  local mode="$2"
  local devices="$3"
  local script topk nodes
  if [[ "$mode" == "linear" ]]; then
    script=scripts/evaluate/dspark_offline_eval.py
    topk=1
    nodes=32
  else
    script=scripts/evaluate/dspark_deeptree_eval.py
    topk=4
    nodes=32
  fi
  local out="$EVAL_ROOT/$name"
  local group_log="$out/logs/group_$(date +%Y%m%d_%H%M%S).log"
  mkdir -p "$out/logs"
  {
    echo "[$(date '+%F %T')] START name=$name mode=$mode devices=$devices draft=$DRAFT topk=$topk nodes=$nodes"
    unset ASCEND_RT_VISIBLE_DEVICES
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=1
    cd /home/z50062551/speculators
    local ds
    for ds in "${DATASETS[@]}"; do
      local ds_out="$out/$ds"
      if [[ -f "$ds_out/summary.json" ]]; then
        echo "[$(date '+%F %T')] SKIP $name/$ds (summary exists)"
        continue
      fi
      mkdir -p "$ds_out/logs"
      local elog="$ds_out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
      echo "[$(date '+%F %T')] RUN $name/$ds log=$elog"
      set +e
      python "$script" \
        --verifier-model "$VERIFIER" \
        --draft-model "$DRAFT" \
        --datasets-root "$DATASETS_ROOT" \
        --datasets "$ds" \
        --output-dir "$ds_out" \
        --ascend-devices "$devices" \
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
  } >>"$group_log" 2>&1
}

log "=== revclip epoch4_end 6-way: linear on 0,1 ; DeepTree k4/n32 on 2,3 ==="
log "draft=$DRAFT"
run_group linear linear "0,1" &
pid_lin=$!
echo "$pid_lin" >"$EVAL_ROOT/logs/linear.pid"
sleep 3
run_group deeptree_k4_n32 deeptree "2,3" &
pid_tree=$!
echo "$pid_tree" >"$EVAL_ROOT/logs/deeptree.pid"
echo "$pid_lin $pid_tree" >"$EVAL_ROOT/logs/all_group_pids.txt"
log "spawned linear pid=$pid_lin  deeptree pid=$pid_tree"
log "monitor=$MON"

fail=0
wait "$pid_lin" || fail=1
log "linear group exit fail=$fail"
wait "$pid_tree" || fail=1
log "ALL_FINISHED fail=$fail"
exit "$fail"
