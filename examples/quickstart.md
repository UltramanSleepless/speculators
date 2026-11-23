# Qwen3-4B DSpark 训练 / 评测 Quickstart

## 路径

| 用途 | 路径 |
|------|------|
| 代码 | `/home/z50062551/speculators` |
| 目标模型 | `/home/z50062551/weights/Qwen3-4B` |
| 草稿（DeepSpec 原版） | `/home/z50062551/weights/dspark_qwen3_4b_block7` |
| 草稿（Speculators 格式） | `/home/z50062551/weights/dspark_qwen3_4b_block7_speculators` |
| TRPO checkpoint（旧 5k trial） | `/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_5k_trial/checkpoints/0` |
| **当前 20k revclip ckpt** | `/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip/checkpoints/epoch4_end` |
| 评测 JSONL | `/home/z50062551/eval` |
| 原始 5k JSONL | `/home/z50062551/datasets/open-perfectblend-qwen3-4b-regen-5k.jsonl` |
| 处理后 Arrow（5k） | `/home/z50062551/datasets/perfectblend_qwen3_4b_5k_processed` |
| 处理后 Arrow（**20k**） | `/home/z50062551/datasets/perfectblend_qwen3_4b_20k_processed` |

## 1. 起容器

镜像：`vllm-ascend:v0300rc2-ds4`，容器名：`dspark-qwen34b-train`（已创建可直接用）。

```bash
# 已存在则跳过创建
docker start dspark-qwen34b-train

# 进入
docker exec -it dspark-qwen34b-train bash
cd /home/z50062551/speculators
```

新建容器（仅首次需要）：

```bash
docker run -d --name dspark-qwen34b-train --privileged --shm-size=64g --network host \
  --device=/dev/davinci0 --device=/dev/davinci1 --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 --device=/dev/davinci6 --device=/dev/davinci7 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /home:/home -w /home/z50062551/speculators \
  vllm-ascend:v0300rc2-ds4 bash -c 'sleep infinity'

# 容器内安装（仅首次）
docker exec -it dspark-qwen34b-train bash -lc '
  cd /home/z50062551/speculators &&
  pip install -e ./hs_connectors --no-deps -q &&
  pip install -e . --no-deps -q &&
  pip install "datasets>=4.0.0,<=5.0.0" accelerate "numpy>=2.0,<2.3" "tqdm<=4.68.4" -q
'
```

## 2. 数据预处理（已做过可跳过）

在容器内执行：

```bash
cd /home/z50062551/speculators
python scripts/prepare_data.py \
  --model /home/z50062551/weights/Qwen3-4B \
  --data /home/z50062551/datasets/open-perfectblend-qwen3-4b-regen-5k.jsonl \
  --output /home/z50062551/datasets/perfectblend_qwen3_4b_5k_processed \
  --seq-length 4096
```

## 3. 起训练（TRPO gold-enter，2+4）

> **当前这组（20k gold-tree revclip）请用第 7 节。** 下面是 1117 gold-enter 5k 的旧入口，不要和 revclip 混用。

这是 **1117 新目标**：让 gold 自己进 top-k / pack，不再把 merge 进去的 gold 放进 PG 比较组。  
入口脚本未改名，仍是 `examples/train/trpo_qwen3_4b_trial.sh`，里面的损失和超参已换成新方案。

NPU 0 留给已有进程。vLLM 用 **1、2**，TRPO 训练用 **3、4、5、6**。两个终端都先 `docker exec -it dspark-qwen34b-train bash`。

```bash
# 终端 1：vLLM（NPU 1,2）
cd /home/z50062551/speculators
VLLM_NPUS=1,2 DP_SIZE=2 bash examples/train/dspark_qwen3_4b_server.sh
```

等服务就绪（返回 `200`）后再开训练：

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8000/v1/models
```

```bash
# 终端 2：TRPO gold-enter + 建树（NPU 3-6，每步 256 个 anchor，hidden states 落盘复用）
cd /home/z50062551/speculators
TRAIN_NPUS=3,4,5,6 NUM_TRAIN_NPUS=4 MAX_STEPS=0 \
  bash examples/train/trpo_qwen3_4b_trial.sh
```

脚本默认（相对旧 run 的变化见第 5、6 节）：

| 项 | 值 | 说明 |
|---|---|---|
| `--from-pretrained` | `dspark_qwen3_4b_block7_speculators` | 仍从官方 DSpark 续训 |
| `--lr` | `3e-5` | 续训 |
| `--optimizer` | `adamw` | 不再用默认 Muon |
| `--tree-top-k` / `--tree-max-nodes` | `4` / `16` | expand + DeepTree pack |
| `--lambda-ce` / `--lambda-rank` / `--lambda-pg` | `1.0` / `1.0` / `0.1` | gold-enter CE + rank + packed PG |
| `MAX_STEPS=0` | 跑完 1 epoch | 冒烟可改成 `20` |

```bash
# 看日志
tail -f /home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_5k_tree_adamw/logs/trpo_*.log

# 停训练
kill $(cat /home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_5k_tree_adamw/logs/trpo.pid)
```

**成功标准（日志）**：盯 `trpo_gold_in_topk`、`trpo_gold_prefix_packed`（此处是连续 in-topk 槽数，不是 pack）、`trpo_ce`。`trpo_pg` 现为 0。

checkpoint 默认仍写：

`/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_5k_tree_adamw/checkpoints`

会覆盖上午那次 PG-only 的 `checkpoints/0`。若要留旧 ckpt，先改名或把脚本里的 `OUTPUT_DIR` 换成新目录。

## 4. 离线评测（DSpark）

用 `scripts/evaluate/dspark_offline_eval.py`，读本地 `/home/z50062551/eval/*.jsonl`。  
草稿必须用 Speculators 格式：`dspark_qwen3_4b_block7_speculators`（不要传 DeepSpec 原版目录）。

默认 `--tree-top-k 1` 为线性 DSpark；`--tree-top-k >= 2` 才是树投机。

多卡是**数据并行**：每张卡各加载一份完整模型，按样本轮询切分后汇总。父进程不要设 `ASCEND_RT_VISIBLE_DEVICES`，交给 `--ascend-devices`。

已知数据集默认样本上限（与 DeepSpec 对齐，可用 `--max-samples` 覆盖）：gsm8k/math500/alpaca/arena-hard-v2/livecodebench=500，humaneval=164，mbpp=256，mt-bench=80，aime25=30。

### 4.1 单卡

```bash
docker exec -it dspark-qwen34b-train bash
cd /home/z50062551/speculators

ASCEND_RT_VISIBLE_DEVICES=3 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
python scripts/evaluate/dspark_offline_eval.py \
  --verifier-model /home/z50062551/weights/Qwen3-4B \
  --draft-model /home/z50062551/weights/dspark_qwen3_4b_block7_speculators \
  --datasets-root /home/z50062551/eval \
  --datasets gsm8k \
  --output-dir /home/z50062551/speculators/eval_results/qwen3_4b_dspark_gsm8k \
  --max-new-tokens 2048 \
  --temperature 0 \
  --dtype bfloat16 \
  --device npu \
  --enable-thinking false \
  --raw-prompt-mode auto \
  --draft-attn-impl sdpa
```

### 4.2 多卡（推荐）

```bash
docker exec -it dspark-qwen34b-train bash
cd /home/z50062551/speculators

PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
python scripts/evaluate/dspark_offline_eval.py \
  --verifier-model /home/z50062551/weights/Qwen3-4B \
  --draft-model /home/z50062551/weights/dspark_qwen3_4b_block7_speculators \
  --datasets-root /home/z50062551/eval \
  --datasets gsm8k,math500,aime25,humaneval,mbpp,livecodebench,mt-bench,alpaca,arena-hard-v2 \
  --output-dir /home/z50062551/speculators/eval_results/qwen3_4b_dspark_official \
  --ascend-devices 3,4,5,6 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --dtype bfloat16 \
  --device npu \
  --enable-thinking false \
  --raw-prompt-mode auto \
  --draft-attn-impl sdpa
```

结果：`summary.json` / CSV 在 `--output-dir`；分片在 `_shards/`。

### 4.3 DeepTree 评测（独立入口，不影响 4.1/4.2）

用 `scripts/evaluate/dspark_deeptree_eval.py`，不改 `dspark_offline_eval.py`。  
展开与原树评测相同，只把打包换成 DeepTree（`leaf-up`）。默认 `--tree-top-k 4`、`--tree-max-nodes 16`、`--temperature 0`。

```bash
docker exec -it dspark-qwen34b-train bash
cd /home/z50062551/speculators

PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
python scripts/evaluate/dspark_deeptree_eval.py \
  --verifier-model /home/z50062551/weights/Qwen3-4B \
  --draft-model /home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_5k_trial/checkpoints/0 \
  --datasets-root /home/z50062551/eval \
  --datasets gsm8k \
  --output-dir /home/z50062551/speculators/eval_results/qwen3_4b_trpo_ckpt0_gsm8k_deeptree \
  --ascend-devices 5,6 \
  --max-new-tokens 2048 \
  --dtype bfloat16 \
  --device npu \
  --enable-thinking false \
  --raw-prompt-mode auto \
  --draft-attn-impl sdpa
```

覆盖默认节点预算或分支宽度时显式传入，例如 `--tree-max-nodes 16 --tree-top-k 4`。结果同样写在 `--output-dir` 的 `summary.json`。

---

## 5. 1117 改动说明（gold-enter TRPO）

算法细节见 `/home/z50062551/trpo.md` 末节「1117 建议修改」。下面只记 **落地了什么、没动什么**。

### 5.1 训练目标（相对上午那次 run）

旧：`L = trpo_pg + 0.1 * gold_NLL`，gold **merge 进树后再进** \(G_d\)，PG 几乎总会有正例。  
新：

\[
L = 1.0\cdot L_{\mathrm{ce}} + 1.0\cdot L_{\mathrm{rank}} + 0.1\cdot L_{\mathrm{pg}}
\]

| 项 | 旧 | 新 |
|---|---|---|
| gold 进预算 | 训练时 merge 进 \(G_d\)，评测没有 | 教师强制 CE + vs 实际 top-k 的 rank，**不 merge** |
| 相对 PG | \(G_d=\) pack top-k ∪ 注入的 gold | 只在 pack 后的草稿节点上算；整层全 0 则 \(A=0\) |
| expand 离散 top-k | `no_grad` | 仍 `no_grad`，梯度只走 gold logit |
| 主日志 | `trpo_pg` 变负当成功 | `trpo_gold_in_topk`、`trpo_gold_prefix_packed` |

`L_{\mathrm{rank}}=\log(1+\sum_{j\in\mathrm{top\text{-}k}}\exp(s_j-s_{\mathrm{gold}}))`。

### 5.2 启动脚本

`examples/train/trpo_qwen3_4b_trial.sh`（`scripts/train_trpo.py`）：

- 新增 `--lambda-pg`（默认 0.1）、`--lambda-rank`（默认 1.0）
- `--lambda-ce` 默认 **0.1 → 1.0**
- 命令没换：仍 `TRAIN_NPUS=3,4,5,6 NUM_TRAIN_NPUS=4 MAX_STEPS=0 bash examples/train/trpo_qwen3_4b_trial.sh`

### 5.3 代码（只动 TRPO 训练）

| 文件 | 改动 |
|---|---|
| `src/speculators/train/trpo/expand.py` | 新增 `gold_enter_loss`；抽出 `_logits_for_prev` / `_target_to_draft_id` |
| `src/speculators/train/trpo/reward.py` | `train_tree_from_packed`、`packed_gold_prefix_len`；`merge_gold_path` 仍保留但不进 PG |
| `src/speculators/train/trpo/loss.py` | `L = λ_ce·CE + λ_rank·rank + λ_pg·PG` |
| `src/speculators/train/trpo/step.py` | 按新目标组 batch；DDP 指标表加上 `trpo_rank` / `trpo_gold_in_topk` / `trpo_gold_prefix_packed` |
| `scripts/train_trpo.py` | 接入上述三个 lambda |
| `tests/unit/train/test_tree_trpo.py` | 进门损失、pack 不含注入 gold、固定指标 schema |

### 5.4 明确没改（其他训练 / 评测不受影响）

- `scripts/train.py` 以及 `examples/train/dspark_*.sh`（原 DSpark CE/TV）
- `scripts/evaluate/dspark_offline_eval.py`、`dspark_deeptree_eval.py`
- `src/speculators/tree/pack.py`（DeepTree 打包语义）
- \(R(v)\) 公式、预训练 CE+TV 整段加回、PPO clip M0

评测仍按第 4 节。新 ckpt 出来后把 `--draft-model` 指到新目录即可。

---

## 6. 1117 槽位 top-k TRPO（不建树）

算法见 `/home/z50062551/trpo.md` 末节。训练目标改成每个槽的词表分布：gold \(+R_d\)，该槽 top-k 其余 token 各 \(-R_d/n_{\mathrm{neg}}\)，再加 \(\lambda_{\mathrm{ce}}=0.1\) 的 gold CE。不 expand。

\[
L=\mathrm{mean}_d\Big[-R_d\big(\log\pi(\mathrm{gold})-\mathrm{mean}_j\log\pi(j)\big)\Big]
+0.1\cdot\mathrm{CE}
\quad R_d=\mathrm{e}^{-d/4}
\]

| 文件 | 改动 |
|---|---|
| `src/speculators/train/trpo/slot.py` | `slot_topk_trpo_loss`：负例均分 \(R\)，加 \(\lambda_{\mathrm{ce}}\mathrm{CE}\) |
| `src/speculators/train/trpo/step.py` | 不再调用 expand / pack / PG |
| `scripts/train_trpo.py` | `--dflash-decay-gamma` 为 \(\gamma\)；`--lambda-ce` 默认 0.1 |
| `tests/unit/train/test_tree_trpo.py` | 1 正 3 负 / 1 正 4 负、均分负例、CE 加权 |

`--lambda-pg` / `--lambda-rank` / `--tree-max-nodes` 仍能解析，训练里不用。`scripts/train.py` 与评测脚本未改。

---

## 7. 当前训练：20k gold-tree revclip（逆向 \(R_d\) + clip \(\varepsilon=0.5\)）

这是现在在跑 / 刚训完的那一组。算法见 `/home/z50062551/trpo1123.md` 末节「1123 gold-tree revclip」。  
`--trpo-mode gold-tree`：评测协议 expand + DeepTree pack（不 merge gold），gold 脊柱上 A/B PPO，PG 用深高浅低 \(R_d\)，\(\rho=\pi/\pi_{\mathrm{ref}}\) clip 到 \([0.5,1.5]\)，\(\pi_{\mathrm{ref}}\) 是冻结官方 DSpark（不是 \(P_{\mathrm{target}}\)）。CE/TV 仍 \(\omega=0.3\)、浅层 \(\exp(-d/4)\)。

布局：**vLLM 在 NPU 1,2**，**训练在 NPU 3,4,5,6**。两个终端都先进入容器。

```bash
docker exec -it dspark-qwen34b-train bash
cd /home/z50062551/speculators
```

### 7.1 起 vLLM（目标 hidden）

若 `:8000` 已经在 1,2 上服务于 Qwen3-4B，可跳过。

```bash
# 终端 1
cd /home/z50062551/speculators
VLLM_NPUS=1,2 DP_SIZE=2 bash examples/train/dspark_qwen3_4b_server.sh
```

等服务就绪：

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8000/v1/models
```

应返回 `200`。

### 7.2 起训练（20k，5 epoch）

实际用的就是这一条：

```bash
# 终端 2（容器内）
cd /home/z50062551/speculators
bash scripts/train_20k_gold_tree_revclip.sh
```

脚本会 `nohup torchrun --nproc_per_node 4`，卡号写死为 `ASCEND_RT_VISIBLE_DEVICES=3,4,5,6`，输出目录：

`/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip/`

**这组已经训完**（`global_step=9854`，`checkpoints/epoch4_end`）。再跑会写到同一 `OUT`。另开 run 先改脚本里的 `OUT=`。

| 项 | 值 |
|---|---|
| `--trpo-mode` | `gold-tree` |
| `--data-path` | `perfectblend_qwen3_4b_20k_processed` |
| `--from-pretrained` / `--ref-model-path` | 官方 `dspark_qwen3_4b_block7_speculators` |
| `--epochs` / `--max-steps` | `5` / `0`（跑满） |
| `--lr` / `--optimizer` / scheduler | `3e-5` / `adamw` / cosine，warmup **500** |
| `--tree-top-k` / `--tree-max-nodes` | `4` / `16`，`leaf-up` |
| `--dspark-omega` / `--loss-fn` | `0.3` / `{"ce": 0.1, "tv": 0.9}` |
| `--dflash-decay-gamma` | `4.0`（CE 浅高深低；PG 在代码里翻转） |
| `--ppo-clip-eps` | **`0.5`** |
| `--max-anchors` / `--max-trpo-anchors` | `256` / `32` |
| `--target-layer-ids` | `1 9 17 25 33` |
| `--on-generate` | `delete` |

```bash
# 看日志
tail -f /home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip/logs/trpo_*.log

# 停训练
kill $(cat /home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip/logs/trpo.pid)
```

日志主看 `trpo_gold_in_topk`、`trpo_gold_prefix_packed`、`trpo_mean_reward_gold`（翻转后应约 0.4+，不要钉在 1.0）、`trpo_pg`（clip 后幅度应小于未裁剪那组）。不要把 `trpo_pg` 越来越正当成功。

评测把 `--draft-model` 指到 `.../checkpoints/epoch4_end`（或 `epoch{1,2,3}_end`）。线性用 `dspark_offline_eval.py --tree-top-k 1`；原树用同一脚本 `--tree-top-k 4 --tree-max-nodes 32`；DeepTree 用 `dspark_deeptree_eval.py`。

### 7.3 小规模 / 换卡（可选）

`examples/train/trpo_qwen3_4b_gold_tree.sh` 是同一套 gold-tree 损失的通用包装，默认 **5k 数据、2 张训练卡（3,4）**。20k 那次不要用它的默认路径。若要用：

```bash
# 仍须先起 7.1 的 vLLM
DATA_PATH=/home/z50062551/datasets/perfectblend_qwen3_4b_20k_processed \
OUTPUT_DIR=/home/z50062551/speculators/output/trpo_qwen3_4b_perfectblend_20k_gold_tree_e5_cosine_revclip \
EPOCHS=5 TRAIN_NPUS=3,4,5,6 NUM_TRAIN_NPUS=4 PPO_CLIP_EPS=0.5 \
ON_GENERATE=delete \
  bash examples/train/trpo_qwen3_4b_gold_tree.sh
```

注意：这个包装脚本 **没有** `--scheduler-type cosine` / `--scheduler-warmup-steps 500`。要复现当前 20k run，用 7.2 的 `train_20k_gold_tree_revclip.sh`。
