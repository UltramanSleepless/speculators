#!/usr/bin/env bash
# logq epoch1_end: origtree k=6 / 48, GSM8K only, 4 NPUs.
# Must run inside dspark-qwen34b-train.
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_g8_3ep_logq/checkpoints/epoch1_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_ce_topk_atom_fkl_g8_3ep_logq_epoch1_origtree_k6_n48"
DEVICES="0,1,2,3"

mkdir -p "$EVAL_ROOT/logs" "$EVAL_ROOT/gsm8k/logs"
MON="$EVAL_ROOT/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON" 2>&1
echo $$ >"$EVAL_ROOT/logs/eval.pid"
log() { echo "[$(date '+%F %T')] $*"; }

log "=== logq epoch1 origtree k=6 n=48 GSM8K on NPU $DEVICES ==="
unset ASCEND_RT_VISIBLE_DEVICES
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
cd /home/z50062551/speculators

out="$EVAL_ROOT/gsm8k"
elog="$out/logs/eval_4npu_$(date +%Y%m%d_%H%M%S).log"
log "START gsm8k log=$elog"
set +e
python scripts/evaluate/dspark_offline_eval.py \
  --verifier-model "$VERIFIER" \
  --draft-model "$DRAFT" \
  --datasets-root "$DATASETS_ROOT" \
  --datasets gsm8k \
  --output-dir "$out" \
  --ascend-devices "$DEVICES" \
  --tree-top-k 6 \
  --tree-max-nodes 48 \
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
