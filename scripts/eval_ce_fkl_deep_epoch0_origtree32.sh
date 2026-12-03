#!/usr/bin/env bash
# CE+topk_atom_fkl deep-exp epoch0_end: official original-tree k=4 / 32.
# 4 NPUs 0-3 (gsm8k/humaneval already done; remaining: mt-bench → swe-bench → aime24). Serial:
# gsm8k → humaneval → mt-bench → swe-bench → aime24
# Must run inside dspark-qwen34b-train.
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_deep/checkpoints/epoch0_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_ce_topk_atom_fkl_deep_epoch0_origtree_k4_n32"
DEVICES="0,1,2,3"
DATASETS=(gsm8k humaneval mt-bench swe-bench aime24)

mkdir -p "$EVAL_ROOT/logs"
MON="$EVAL_ROOT/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON" 2>&1
echo $$ >"$EVAL_ROOT/logs/eval.pid"
log() { echo "[$(date '+%F %T')] $*"; }

log "=== 20k ce+fkl deep epoch0_end official origtree k=4 n=32 on NPU $DEVICES ==="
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
  elog="$out/logs/eval_$(date +%Y%m%d_%H%M%S).log"
  log "START $ds log=$elog"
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
