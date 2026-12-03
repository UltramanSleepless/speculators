# 树 ACL：局部名次、路径分、以及该用什么损失

结论先写：**origtree ACL 要涨，gold（target argmax）必须在 gold 父节点的条件 logits 局部 top-k 里，且这条 gold 前缀的累计路径分要挺过同层 frontier 裁剪和全局 pack。** 线性 CE / `topk_atom_fkl` / TV / EAL 都不对准这两道关。应对齐的是 \(L_{\mathrm{local}}+L_{\mathrm{path}}\)，不是再优化 overlap 期望。

变宽树（更大 `tree-top-k` / `tree-max-nodes`）只能把「差几名」的 gold 收进来；排得很后、或父节点已经不在树上的 gold，加宽也进不去。那是训练问题，不是预算问题。

相关：

- 五版训练对照（hinge → listwise → misswide → argmaxgold）：[gold_tree_ranking_runs.md](gold_tree_ranking_runs.md)
- epoch0_end 建树 / 打包规则 GSM8K：[tree_pack_gsm8k_epoch0.md](tree_pack_gsm8k_epoch0.md)
- 建树协议：[TREE_SPECULATIVE_OFFLINE_EVAL.md](../TREE_SPECULATIVE_OFFLINE_EVAL.md)
- 训练 ACL ≠ origtree ACL：[loss_vs_accept_len.md](../developer/loss_vs_accept_len.md)
- 训练策略总览（CE/TV/EAL 等）：[training_strategy.md](../paper/training_strategy.md)

---

## 1. Origtree 在验什么

官方 origtree：`temperature=0`，`tree-top-k=k`（默认 4），`tree-max-nodes=N`（默认 32）。验证 **不用** \(\min(p,q)\)，也不做拒绝采样：从 anchor 起，看当前节点的孩子里有没有 target **argmax**，有就走下去，再加一个 bonus。

\[
\mathrm{ACL}=1+\frac{\text{接受的 draft token 数}}{\text{proposal 轮数}}
\]

这里的 gold 就是 **target greedy 续写**，不是 overlap 最大的词。验证阶段只问「在不在孩子里」，不问「是不是第 1 名」。

所以树 ACL 涨起来的充分条件是 gold 被 **装进树**，不是 gold 的 \(q\) 在全词表上最高。

---

## 2. 建树的两道关（外加前缀）

本地 TreeSpark 一轮（`build_dspark_tree_proposal`）：

1. backbone 一次前向，得到每层共享的 \(L_d\) 和 hidden。
2. 每个 frontier 父节点：\(z=L_d+\mathrm{Markov}(\mathrm{parent})\)，取 top-\(k\) 孩子。
3. 该层所有孩子按 **累计路径 logprob** 裁回 \(k\) 条，作为下一层 frontier。
4. 全部候选按路径分排序，在 \(N\) 的预算下打包；浅层优先 + 路径分单调不增 ⇒ 前缀闭合。
5. 一次 target 树验证，沿 argmax 匹配孩子。

对应到 gold 脊柱 \(g_{-1}=\mathrm{anchor},\;g_0,g_1,\ldots\)：

```text
gold 父节点已在树里
    → 关 1 局部名次：g_d 进该父的 top-k 孩子
    → 关 2 路径分：这条前缀挺过 frontier top-k 和全局 pack
    → 验证：孩子里有 target argmax（过关即可，不必第 1 名）
```

深度 \(d\) 的两个量：

\[
z_d=L_d+\mathrm{Markov}(g_{d-1}),\quad
q_d=\mathrm{softmax}(z_d),\quad
p_d^{\mathrm{gold}}=q_d(g_d)
\]

\[
S_d^{\mathrm{gold}}=\sum_{i\le d}\log q_i(g_i\mid g_{i-1})
\]

\(S_d^{\mathrm{gold}}\) 就是建树用的 path score。只对 gold 做 \(-\log q_d(g_d)\) 已经在抬这条路径的绝对分；缺的是 **相对名次**（相对兄弟、相对堂兄弟）。

**前缀闭合：** 第 \(d\) 层 gold 必须挂在 gold 父上。第 2 层没留下，第 3 层局部名次再好也接不上脊柱。

现有 `gold-tree` PPO 的 A/B 就是按「当前树孩子集合里有没有 gold」分的：在走 A（抬 gold、压树上其它 token），不在走 B（拉 gold、压当前树赢家）。expand 整段 `no_grad`，负例是已经进树的节点，不是把 gold 挤掉的那第 \(k\) 个兄弟，路径关也没有显式 \(S_d\)。

---

## 3. 为什么 CE / FKL / EAL 都不对口

| 损失 | 抬 gold 绝对 \(q\) | 关 1 局部 top-k | 关 2 路径分名次 |
|---|---|---|---|
| CE / `topk_atom_fkl` | 是（线性 gold 轨迹） | 间接（softmax） | 只抬 \(S^{\mathrm{gold}}\)，不看对手 |
| TV / LK | overlap，不是 argmax | 否 | 否 |
| WTV / REAL（块级 EAL） | 线性链 overlap 期望 | 否 | 否 |
| 现 gold-tree A/B | 有 | 只在 **已进树** 的孩子里排 | 无显式 \(S_d\) |

训练日志里的 `accept_len` 是线性 overlap 连乘期望；origtree ACL 是树 greedy 匹配。二者不是同一个量，见 [loss_vs_accept_len.md](../developer/loss_vs_accept_len.md)。

**\(L_{\mathrm{path}}\) 不是 EAL 损失。**

- EAL：\(\mathbb{E}[L]=\sum_k P(L\ge k)\)。sampling 下 \(P(L\ge k)\) 是 \(\alpha=\sum\min(p,q)\) 的连乘。没有树，没有其它枝。
- \(L_{\mathrm{path}}\)：gold 路径 logprob 去跟 **别的枝的 \(S\)** 比名次，为的是进 frontier / pack。

容易混的一层：线性 greedy 时 \(P(L\ge d)=\prod_{i\le d}q_i(g_i)=\exp(S_d^{\mathrm{gold}})\)，抬 \(S^{\mathrm{gold}}\) 会间接抬 greedy 存活概率。但 EAL 还要把各档 \(P(L\ge k)\) **加** 起来；\(L_{\mathrm{path}}\) 额外做的是 **相对排序**。树 ACL 更接近「gold 前缀有没有被装进树」的离散长度。

冲着 origtree ACL，主损失应是局部名次 + 路径分；EAL / TV 最多当很小的辅助项。线性 T>0 拒绝采样才该把 EAL 当主损失。

---

## 4. 建议的两项损失

Teacher-force **gold 脊柱**（父节点永远是 \(g_{d-1}\)，即使这轮 expand 没选中它）。负样本来自一次与评测同构的 expand/pack（`no_grad`，当硬负例）。gold 脊柱上的 \(z_d,S_d\) 必须带着梯度。

### 4.1 \(L_{\mathrm{local}}\)：关 1

在 gold 父上，看 \(z_d\) 的第 \(k\) 名（gold 已在 top-k 则用第 \(k\) 名；不在则用占坑的第 \(k\) 名）：

\[
L_{\mathrm{local}}^{(d)}=\operatorname{softplus}\bigl(z_{(k)}-z_d(g_d)+m_{\mathrm{loc}}\bigr)
\]

\(m_{\mathrm{loc}}\approx 0.2\sim 0.5\)。gold 已稳进且间隔够大 → 0。没进 → 只跟门槛上那个词对决，不跟全词表 CE 乱压。

listwise 写法（更稳）：

\[
L_{\mathrm{local}}^{(d)}=-\log\frac{e^{z_d(g_d)/\tau}}{e^{z_d(g_d)/\tau}+\sum_{j\in\mathrm{Top}k}e^{z_d(j)/\tau}}
\]

### 4.2 \(L_{\mathrm{path}}\)：关 2

\[
L_{\mathrm{path}}^{(d)}=\operatorname{softplus}\bigl(S_{(k)}^{\mathrm{sg}}-S_d^{\mathrm{gold}}+m_{\mathrm{path}}\bigr)
\]

\(S_{(k)}^{\mathrm{sg}}\) 是该层 frontier 第 \(k\) 条路径分（stop-gradient）。全局 pack 可以把 \(k\) 换成预算下第 \(N\) 名；先做 frontier 通常够，因为 packing 也是 path 分 + 浅层优先。

listwise 版：把 gold 的 \(S_d\) 和该层对手路径分放进同一个 softmax。

### 4.3 相加

\[
L=\sum_d w_d\Big(L_{\mathrm{local}}^{(d)}+\lambda L_{\mathrm{path}}^{(d)}\Big)+\omega L_{\mathrm{aux}}
\]

- \(w_d\)：浅层更大（前缀断了后面全废）。用 \(\beta^{d}\) 或 \(\exp(-d/\gamma)\)。**不要**再用 `deep-exp-decay` 把深槽权得更重。
- \(L_{\mathrm{aux}}\)：少量 CE 或 `lk_hybrid`（\(\omega=0.1\sim 0.3\)）防冷启动。现有 gold-tree 的 \(\omega L_{\mathrm{dspark}}\) 是这个角色。
- expand / pack 保持 `no_grad`；不要对整棵离散树先做 PPO。

vanilla Markov 不读 hidden：\(L_{\mathrm{local}}/L_{\mathrm{path}}\) 仍会同时更新 draft backbone（经 \(L_d\)）和 Markov（经 bias）。和现在 `topk_atom_fkl` 打在「backbone logits + Markov bias」上是同一条反传路。

---

## 5. 变宽树的实验：预算只解释一小截

实测（同一套权重、origtree）：

| 配置 | 接受长度 | 每轮节点 | tok/s |
|---|---:|---:|---:|
| k=4, pack 32 | 7.312 | 32 | 177.8 |
| k=6, pack 48 | 7.392 | 48 | 175.0 |

接受长度只 +0.08，节点 +50%。变宽能多收的，是 gold 父上已经排在第 5–6 名、或 path 分卡在第 33–48 名的那些。

**加大 k 对关 1 有利，对关 2 不一定有利。** 实现是每个父 top-k 之后，整层再按路径分裁回 **k** 条。k 从 4→6，候选从 `width×4` 变成 `width×6`，活到下一层的仍是 6 条。错枝变多，gold 路径分若不是前 k，照样被挤掉。

剩下「怎么加宽都进不去」的 gold，不是 pack 装不下，是分排不进去：

| 失败模式 | 加宽救得了吗 | 该谁修 |
|---|---|---|
| gold 在 gold 父上 rank \(>k\)（例如第 20） | 略加大 k 救不了 | \(L_{\mathrm{local}}\) |
| gold 父已经不在树上 | 后面 k=100 也在错误父上长 | 更浅层的 \(L_{\mathrm{path}}\) / 前缀 |
| 进了孩子表，frontier 被挤掉 | 加大 k 可能更挤 | \(L_{\mathrm{path}}\) |
| \(z_d(g_d)\) 接近垫底 | 否，差的是数量级 | 训练；backbone+Markov |

这三堆（局部 rank、父缺失、frontier 失败）要分开数，不要只看总 ACL。

---

## 6. 落地顺序和监控

1. 只上 \(L_{\mathrm{local}}\)。看每层 gold 在 gold 父上的 rank，目标 \(\le k\)。
2. 再加 \(L_{\mathrm{path}}\)，负例用同层 frontier path 分。看 packed gold 前缀长度。
3. 保留很小的 \(\omega L_{\mathrm{aux}}\)。
4. 先不要 PPO/clip；两项都是可微 ranking，比现 A/B 更贴两道关。

**不要**再用训练 `accept_len`（overlap 连乘）当主指标。用：

- 每层 gold 在 gold 父上的 rank（以及 \(>k\) 的比例）
- 每层 \(S^{\mathrm{gold}}\) 在 frontier 里的 rank
- packed gold 前缀长度 / `trpo_gold_in_topk`
- 父缺失 vs 局部失败 vs frontier 失败的计数

挂接位置：`gold-tree` 模式（`src/speculators/train/trpo/gold_tree.py`）。expand/pack 仍是 `no_grad` 负例矿工；主损失是 listwise local+path，不再用 A/B PPO / hinge。

---

## 7. 当前落地（listwise + 随机 TRPO anchor）

Hinge 只打第 \(k\) 名，过门后梯度为 0，所以会出现 hinge 下降、`in_topk` / packed 前缀不动。改成：

\[
L_{\mathrm{local}}^{(d)}=\log\Bigl(1+\sum_{j\in\mathrm{top}k\setminus\{g\}}\exp(z_j-z_g)\Bigr)
\]

\[
L_{\mathrm{path}}^{(d)}=\log\Bigl(1+\sum_{r\in\mathcal{F}_d}\exp(S_r^{\mathrm{sg}}-S_g)\Bigr)
\]

\[
w_d=e^{-d/\gamma}\bigl(1+\alpha\,\mathbf{1}[d=\text{first miss}]\bigr),\quad
L=\mathrm{mean}_d\bigl[w_d(L_{\mathrm{local}}+\lambda L_{\mathrm{path}})\bigr]+\omega L_{\mathrm{dspark}}
\]

- **Local** 打满当前占坑的 top-k（不含 gold 自己），无 ReLU 死区。
- **Path** 只在 gold 父节点还在 packed 前缀上时计算；父节点 miss 之后 \(L_{\mathrm{path}}=0\)，local 仍 teacher-force。
- **First-miss 加权**：截断 ACL 的那一层 \(\times(1+\alpha)\)，默认 \(\alpha=1\)。
- **TRPO anchor**：`--max-anchors 256` 仍是 backbone 随机块；`--max-trpo-anchors 128` 再从这些块里 `randperm`，**不要** `valid_idx[:128]`。
- 训练 `tree-max-nodes=32` 对齐评测 pack；默认 \(\omega=0\)，确认 `trpo_gold_in_topk` / `trpo_gold_path_in_k` / `trpo_gold_prefix_packed` 动了再加 CE。

---

## 8. 诊断日志（先看再改损失）

`in_topk≈0.90` 是 7 层平均，看不出 miss 在哪一层、是 local 墙还是 path/pack。gold-tree 现在每步打这些标量（DDP 均值）：

| 指标 | 含义 |
|---|---|
| `trpo_gold_rank` | gold 在 gold 父 logits 上的 1-indexed 平均 rank |
| `trpo_rank_gt_k` / `trpo_rank_gt_20` | rank \(>k\) / \(>20\) 的层比例 |
| `trpo_d0_in_k` … `trpo_d6_in_k` | 每层 local top-k 命中率 |
| `trpo_miss_frac` | packed 前缀没走满的树比例 |
| `trpo_miss_depth` | 这些树 first-miss 的平均深度 |
| `trpo_d0_miss` … `trpo_d6_miss` | first-miss 深度直方图（占全部树） |
| `trpo_miss_rank` | first-miss 那一层 gold 的平均 rank |
| `trpo_miss_local` | 父节点已展开，gold 没进 local top-k |
| `trpo_miss_frontier` | 进了 local top-k，path 分没挺过 keep-k |
| `trpo_miss_pack` | path 能进 frontier，pack 预算丢掉 |
| `trpo_miss_parent` | 父节点在 packed 里，但没进 live frontier，没被展开 |

四个原因 + 走满前缀应满足：`miss_local+miss_frontier+miss_pack+miss_parent ≈ miss_frac`。

怎么读：

- `miss_local` 高且 `miss_rank` \(\gg k\)（比如 20+）：负例必须宽于 top-4，只打当前 k 个坑没用。
- `miss_local` 高但 `miss_rank` 只略大于 k：加宽 k / 现有 listwise 可能够。
- `miss_parent` / `miss_frontier` 高：浅层 path 关，hard-mine 短前缀。
- `miss_pack` 高：对齐 pack=32 之后仍掉，才是预算问题。
- `d0_in_k` 已经低：浅层 local 是 ACL 的根，损失应压 first-miss 而不是 7 层平均。

诊断档（`listwise_a128_diag`）189 步已钉死：`miss_frac≈0.50`，local 56% / frontier 44% / pack≈0 / parent=0，`d0_in_k=0.97→d6=0.82`。

---

## 9. 下一档损失（first-miss + 宽负例）

只在 packed 前缀截断的那一层 \(d^\star\) 反传。走满的树 \(L=0\)。

\[
L_{\mathrm{local}}^{\mathrm{wide}}=\log\Bigl(1+\sum_{j:\,z_j>z_g}\exp(z_j-z_g)\Bigr)
\]

\[
L=\operatorname{mean}_{\mathrm{miss}}\Bigl[e^{-d^\star/\gamma}\bigl(L_{\mathrm{local}}^{\mathrm{wide}}+\lambda L_{\mathrm{path}}\mathbf{1}[\mathrm{local\ in\ }k]\bigr)\Bigr]
\]

Path 负例仍是 live frontier（detach）。看 `miss_local` / `rank_gt_k` / `miss_frontier` / packed 前缀是否动。
