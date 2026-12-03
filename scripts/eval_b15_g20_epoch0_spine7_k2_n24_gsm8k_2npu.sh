#!/usr/bin/env bash
# epoch0_end: greedy spine for 7 layers, local top-2 leaves on the last 8.
# Pool = 7 + 8*2 = 23, pack 24. GSM8K on 2 NPUs. Inside dspark-qwen34b-train.
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_b15_g20_3ep/checkpoints/epoch0_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_spine7_k2_n24"
DEVICES="${DEVICES:-1,2}"

mkdir -p "$EVAL_ROOT/logs"
MON="$EVAL_ROOT/logs/monitor_2npu_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON" 2>&1
echo $$ >"$EVAL_ROOT/logs/eval.pid"
log() { echo "[$(date '+%F %T')] $*"; }

log "=== b15 g20 epoch0_end spine7 greedy + tail topk=2 pack24 gsm8k on NPU $DEVICES ==="
log "draft=$DRAFT"
unset ASCEND_RT_VISIBLE_DEVICES
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
cd /home/z50062551/speculators

out="$EVAL_ROOT/gsm8k"
if [[ -f "$out/summary.json" ]]; then
  log "SKIP gsm8k (summary exists)"
  exit 0
fi
mkdir -p "$out/logs"
elog="$out/logs/eval_2npu_$(date +%Y%m%d_%H%M%S).log"
log "START gsm8k devices=$DEVICES log=$elog"
set +e
python scripts/evaluate/dspark_offline_eval.py \
  --verifier-model "$VERIFIER" \
  --draft-model "$DRAFT" \
  --datasets-root "$DATASETS_ROOT" \
  --datasets gsm8k \
  --output-dir "$out" \
  --ascend-devices "$DEVICES" \
  --block-size 15 \
  --tree-top-k 2 \
  --tree-max-nodes 24 \
  --tree-spine-greedy-layers 7 \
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
  log "FAIL gsm8k rc=$rc (see $elog)"
  exit "$rc"
fi
log "DONE gsm8k"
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
log "=== all done ==="
