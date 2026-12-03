#!/usr/bin/env bash
# logq 20k CE+FKL g8 3ep epoch1_end: official origtree k=4 / 32.
# Waits for an idle NPU. Skips 0 (sim_platform) and 1,2 while this run's vLLM holds them.
# Must run inside dspark-qwen34b-train.
set -euo pipefail

DRAFT="/home/z50062551/speculators/output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_g8_3ep_logq/checkpoints/epoch1_end"
VERIFIER="/home/z50062551/weights/Qwen3-4B"
DATASETS_ROOT="/home/z50062551/eval"
EVAL_ROOT="/home/z50062551/speculators/eval_results/qwen3_4b_ce_topk_atom_fkl_g8_3ep_logq_epoch1_origtree_k4_n32"
DATASETS=(gsm8k humaneval mt-bench swe-bench aime24)

mkdir -p "$EVAL_ROOT/logs"
MON="$EVAL_ROOT/logs/monitor_$(date +%Y%m%d_%H%M%S).log"
exec >>"$MON" 2>&1
echo $$ >"$EVAL_ROOT/logs/eval.pid"
log() { echo "[$(date '+%F %T')] $*"; }

pick_device() {
  python3 - <<'PY'
import re, subprocess
out = subprocess.check_output(["npu-smi", "info"], text=True, errors="replace")
busy = {}
in_proc = False
# Process name is blank for host jobs seen from inside the container, so do not require it.
pat = re.compile(r"\|\s*(\d+)\s+\d+\s+\|\s*\d+\s+\|[^|]*\|\s*(\d+)\s+\|")
for line in out.splitlines():
    if "Process id" in line and "Process memory" in line:
        in_proc = True
        continue
    if not in_proc:
        continue
    m = pat.search(line)
    if m:
        npu = int(m.group(1))
        mem = int(m.group(2))
        busy[npu] = max(busy.get(npu, 0), mem)
# 7 first, then the train cards. Never 0 (sim_platform) or 1,2 (vLLM for this run).
for n in (7, 6, 5, 4, 3):
    if busy.get(n, 0) < 2000:
        print(n)
        break
PY
}

log "=== logq epoch1_end origtree k=4 n=32 waiting for an idle NPU ==="
log "draft=$DRAFT"
DEVICES=""
for _ in $(seq 1 240); do
  DEVICES="$(pick_device || true)"
  if [[ -n "$DEVICES" ]]; then
    break
  fi
  log "no idle NPU yet (skip 0/1/2); sleep 30s"
  sleep 30
done
if [[ -z "$DEVICES" ]]; then
  log "ERROR: no idle NPU after 2h"
  exit 1
fi
log "using NPU $DEVICES"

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
