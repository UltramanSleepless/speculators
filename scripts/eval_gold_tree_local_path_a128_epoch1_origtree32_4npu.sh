#!/usr/bin/env bash
# gold-tree local+path a128 epoch1_end: official origtree k=4 / 32 on 4 NPUs.
# Devices 3,4,5,6 freed after stopping that training run.
# Serial: gsm8k → humaneval → mt-bench → swe-bench → aime24
# Must run inside dspark-qwen34b-train.
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_local_path_a128/checkpoints/epoch1_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_gold_tree_local_path_a128_epoch1_origtree_k4_n32"
DEVICES="${DEVICES:-3,4,5,6}"
DATASETS=(gsm8k humaneval mt-bench swe-bench aime24)

mkdir -p "$EVAL_ROOT/logs"
MON="$EVAL_ROOT/logs/monitor_4npu_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON" 2>&1
echo $$ >"$EVAL_ROOT/logs/eval.pid"
log() { echo "[$(date '+%F %T')] $*"; }

log "=== gold-tree local+path a128 epoch1_end origtree k=4 n=32 on NPU $DEVICES ==="
log "draft=$DRAFT order=${DATASETS[*]}"
unset ASCEND_RT_VISIBLE_DEVICES
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
cd /home/z50062551/speculators

for ds in "${DATASETS[@]}"; do
  out="$EVAL_ROOT/$ds"
  if [[ -f "$out/summary.json" ]]; then
    log "SKIP $ds (summary exists)"
    continue
  fi
  mkdir -p "$out/logs"
  elog="$out/logs/eval_4npu_$(date +%Y%m%d_%H%M%S).log"
  log "START $ds devices=$DEVICES log=$elog"
  set +e
  python scripts/evaluate/dspark_offline_eval.py \
    --verifier-model "$VERIFIER" \
    --draft-model "$DRAFT" \
    --datasets-root "$DATASETS_ROOT" \
    --datasets "$ds" \
    --output-dir "$out" \
    --ascend-devices "$DEVICES" \
    --tree-top-k 4 \
    --tree-max-nodes 32 \
    --max-new-tokens 2048 \
    --temperature 0 \
    --dtype bfloat16 \
    --device npu \
    --enable-thinking false \
    --raw-prompt-mode auto \
    --draft-attn-impl sdpa \
    >"$elog" 2>&1
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    log "FAIL $ds rc=$rc (see $elog)"
    exit "$rc"
  fi
  log "DONE $ds"
  python3 - "$out/summary.json" <<'PY' || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("  no summary")
    raise SystemExit
data = json.loads(p.read_text())
row = data[0] if isinstance(data, list) else data
print(
    f"  acc_len={row.get('acceptance_length')} "
    f"n={row.get('num_requests')} "
    f"draft_len={row.get('draft_length')} "
    f"tok/s={row.get('output_tokens_per_second')}"
)
PY
done
log "=== all done ==="
