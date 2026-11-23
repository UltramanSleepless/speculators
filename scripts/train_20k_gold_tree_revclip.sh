#!/usr/bin/env bash
# 20k gold-tree: deep-first PG reward + PPO clip ε=0.5.
# Same recipe as e5 cosine 20k (5 epoch, cosine, warmup 500) except PG reward/clip.
# vLLM already on NPU 1,2 :8000 ; train on NPU 3,4,5,6.
set -euo pipefail

OUT="/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip"
DATA_PATH="/home/z50062551/datasets/perfectblend_qwen3_4b_20k_processed"
MODEL="/home/z50062551/weights/Qwen3-4B"
FROM_PRETRAINED="/home/z50062551/weights/dspark_qwen3_4b_block7_speculators"
VLLM_PORT="${VLLM_PORT:-8000}"

mkdir -p "$OUT/logs" "$OUT/checkpoints"
tlog="$OUT/logs/trpo_$(date +%Y%m%d_%H%M%S).log"
pidfile="$OUT/logs/trpo.pid"

cd /home/z50062551/speculators
echo "[$(date '+%F %T')] Starting 20k gold-tree revclip on NPU 3,4,5,6 -> $tlog"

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
    --max-trpo-anchors 32 \
    --tree-top-k 4 \
    --tree-max-nodes 16 \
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
    --loss-fn '{"ce": 0.1, "tv": 0.9}' \
    --on-missing generate \
    --on-generate delete \
    --request-timeout 120 \
    --num-workers 2 \
  >"$tlog" 2>&1 &
echo $! >"$pidfile"
echo "[$(date '+%F %T')] train torchrun pid $(cat "$pidfile") log=$tlog"
