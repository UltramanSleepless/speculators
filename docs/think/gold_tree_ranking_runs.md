# Gold-tree ranking：五版训练对照

结论先写：**换 hinge / listwise / first-miss / 宽负例 / 教师 argmax gold，都只让 ranking loss 下降，离散进树指标不翻面。** 训练 `in_topk`、packed 前缀、`miss_frac` 钉在开训附近。argmaxgold 的 `in_topk` 从 0.90 抬到 0.92，是换题（gold 从语料 token 改成教师 argmax + 分家截断），不是这版损失把名次打上去了。离线 origtree ACL 没有理由只凭训练曲线预期会涨。

设计动机见 [tree_acl_local_path_loss.md](tree_acl_local_path_loss.md)。本文只记落地的 run 和读数。

---

## 1. 共同设定

| 项 | 值 |
|---|---|
| 数据 | PerfectBlend Qwen3-4B 20k |
| 初始化 | 官方 `dspark_qwen3_4b_block7_speculators` |
| 结构 | DSpark，冻 embed / lm_head，draft 层 + vanilla Markov rank 256 |
| 卡 | 2+4：vLLM 1,2；train 3,4,5,6 |
| 优化 | 5 epoch，lr \(3\times10^{-5}\)，warmup 500，cosine |
| 树 | `tree-top-k=4`，`tree-max-nodes=32`，`leaf-up` |
| Anchor | backbone `--max-anchors 256`，TRPO `--max-trpo-anchors 128` **randperm**（不是 `valid_idx[:128]`） |
| 辅助 | `--dspark-omega 0`，`--path-lambda 1`，checkpoint 每 0.5 epoch |

评测 origtree 要的 gold 是 **当前前缀下 target logits 的 argmax**。官方 CE 的 label 也是这个。前几版树损失用的是 **`input_ids` 续写**。

监控不要看训练 `accept_len`（线性 overlap）。看：

| 指标 | 含义 |
|---|---|
| `trpo_gold_in_topk` | gold 层上，gold 在父节点条件 logits 里进 top-k 的比例 |
| `trpo_gold_prefix_packed` | packed 树里 gold 脊柱连续走了几步（前缀，不是散点计数） |
| `trpo_miss_frac` | 前缀没走完整条 gold 脊柱的树比例 |
| `trpo_miss_local` / `frontier` / `pack` / `parent` | first-miss 断在哪一关 |
| `trpo_d0_in_k`…`d6` | 分深度 local 命中；d0 才是 ACL 的根 |
| `trpo_gold_agree` | 教师 greedy 和语料 token 一致的槽位比例（argmaxgold 才有） |

---

## 2. 五版一览

| 版 | 目录 | gold | 损失 | 后期 `in_topk` | 后期前缀 | 后期 miss |
|---|---|---|---|---:|---:|---:|
| hinge | `..._local_path_a128` | 语料 token | 全层 hinge local+path | 0.90 | 4.65 | — |
| listwise | `..._listwise_a128` | 语料 token | 全层 listwise vs top-k | 0.90 | 5.22 | — |
| diag | `..._listwise_a128_diag` | 语料 token | 同上 + 分关日志 | 0.89 | 5.05 | 0.51 |
| misswide | `..._misswide_a128` | 语料 token | first-miss + 宽负例 | 0.89 | 4.88 | 0.54 |
| argmaxgold | `..._argmaxgold_a128` | 教师 argmax，分家截断 | 同 misswide | **0.92** | 4.78 | 0.38 |

`in_topk` 跨版不能直接比：argmaxgold 的 gold 更短、更接近 CE 已经在优化的词。同深度 `d0_in_k` 五版都在 0.97。

---

## 3. 各版

### 3.1 Hinge local + path

删掉 A/B PPO / \(\rho\) clip。expand 仍 `no_grad`。

\[
L_{\mathrm{local}}=\mathrm{softplus}(z_{(k)}-z_g+m),\quad
L_{\mathrm{path}}=\mathrm{softplus}(S_{(k)}^{\mathrm{sg}}-S_g+m)
\]

对 7 层 × 128 树做均值。Hinge 过门后梯度为 0。

开训 `in_topk≈0.88`，后期 `≈0.90`，前缀 4.54→4.65。loss 在降，门几乎不动。

### 3.2 Listwise vs 当前 top-k

去掉 ReLU 死区，负例是占坑的 top-k（不含 gold）：

\[
L_{\mathrm{local}}=\log\Bigl(1+\sum_{j\in\mathrm{top}k\setminus\{g\}}\exp(z_j-z_g)\Bigr)
\]

path 对 live frontier 做同样的 listwise。warmup 后 loss 1.51→1.36，`in_topk` / `path_in_k` / 前缀钉在 0.90 / 0.90 / 5.08。

### 3.3 诊断档（同一损失，加日志）

189～430 步已经够读：

| | 值 |
|---|---|
| `miss_frac` | ≈0.50 |
| 原因 | local 56% / frontier 44% / pack≈0 / parent=0 |
| `d0_in_k` → `d6` | 0.97 → 0.82 |
| first-miss 深度 | ≈3.35 |
| `rank>k` / `>20` | ≈10% / 4.5% |

两层误判当时被当成下一档的依据：

1. 负例太窄（rank≪k 时 top-4 打不穿）。
2. 7 层均值把 first-miss 稀释掉了。

### 3.4 First-miss + 宽负例（misswide）

只在 packed 前缀截断的 \(d^\star\) 反传；走满的树 \(L=0\)。

\[
L_{\mathrm{local}}^{\mathrm{wide}}=\log\Bigl(1+\sum_{j:\,z_j>z_g}\exp(z_j-z_g)\Bigr)
\]

path 仅当该层 local 已进 k。满 lr 后 loss 3.30→2.51（step 1353），前缀 5.13→4.93，`miss_frac` 0.49→0.53，`rank>k` 0.10→0.11。离散指标略差或持平。

宽负例确实在压 logit 差（loss 降），没有把 gold 翻进 top-k。

### 3.5 Gold = 教师 argmax（argmaxgold，当前）

`_gold_tokens_from_target_logits`：槽位 \(d\) 的 gold 是 `argmax(targets[slot])`。captured logits 是教师强制在**语料前缀**上的。深度 0 就是 origtree 第一个 accept；后面只有 greedy 碰巧等于语料 token 时，前缀才和 origtree 一致。第一次分家：留下这个 greedy token，脊柱截断——再往后没有「沿 greedy 走」的教师 logits。

`trpo_gold_agree≈0.94`：大约 6% 槽位语料 ≠ 教师 greedy。不是之前 10% local miss 的全部。

满 lr 后（step 500→898）loss 2.98→2.77，`in_topk` 0.925→0.921，前缀 4.86→4.78，miss 0.36→0.38。又是 loss 降、门不动。

`in_topk` 相对前几版高 0.03，来自：

1. 那 6% 错词不再记 0（CE 本来就把 argmax 排前面）。
2. 截断让均值更偏向浅层（d0 本来就 0.97）。d6 的 0.86 vs 旧 0.82 还带选择偏差：只有一路都和语料一致的树才进 d6。

同深度 `d0_in_k` 仍是 0.97。

---

## 4. 跨版病理

每一版都是：

```text
ranking loss ↓
in_topk / packed 前缀 / miss_frac  横着走（或略差）
```

解释：

- **官方 CE 已经在优化同一个 argmax 的全词表名次。** listwise / 宽负例是它的子集或再加权，没有新的表示能力。剩下进不了 top-k 的，是 vanilla Markov（\(W_2 W_1(\mathrm{prev})\)，rank 256）+ 冻 embed 分不开的残差，换损失形状推不动。
- **均值 / first-miss / 宽负例** 改的是梯度落在哪一层、打哪些对手，不改模型能不能表示「这个父节点下 gold 进前 4」。
- **语料 gold ≠ 评测 gold** 会让前几版和 CE 对着干。argmaxgold 消掉了这件事，门仍然不动，说明错 gold 不是主因，只是噪声。
- 训练 `in_topk` 不是离线 ACL。ACL 要跑同样的 origtree eval。按曲线，这五版都不该当「能涨 ACL」的候选。

path 的 40%+ frontier miss：first-miss 上 prefix \(S\) 被 stop-grad，只推最后一跳。local 已进 k 时，缺口往往在更浅的累计分上，这版 path 本来就够不着。

---

## 5. 指标怎么读（避免再误判）

- **前缀** = gold 脊柱从根连续匹配了几步，不是「树里有几个 gold token」。
- **不要**拿 argmaxgold 的 `in_topk` 直接比 misswide：gold 集合和脊柱长度都变了。比 `d0_in_k`，或同一 gold 定义下开训 vs 满 lr。
- `gold_agree` 不会被训练拉动。它量的是数据和教师 greedy 的重合，不是 draft。
- loss 单独降没有信息。misswide / argmaxgold 都演示过：logit 间隔在收，离散门不翻。

---

## 6. 下一步（按优先级）

1. **先不要再改 listwise 形状。** 五版已经足够否定「换 ranking 公式就能翻门」。
2. 要对齐 origtree 整条 7 步脊柱：离线用同一台 Qwen3-4B、**T=0** 重生成 20k。现有 vLLM 是对已有 `input_ids` 抽 hidden，把 serving 温度改成 0 不会改数据里的词。训练逐步重滚只有在「非 greedy 前缀上也要满 7 层」时才值得。
3. 真要涨 ACL：容量 / 父节点条件（gated/rnn Markov、解冻 embed）或换目标（仍保留少量 CE，而不是纯 ranking）。那已经超出「只改训练策略、不动结构」的原约束。
4. 任何新 run 用 origtree 离线 eval 当判决，不要用训练 `in_topk`。argmaxgold 最多当「少和 CE 对着干」的对照，不当正样本。
