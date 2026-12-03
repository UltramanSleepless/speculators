# 树建树 / 打包规则：epoch0_end GSM8K 对照

结论先写：**同一套 Qwen3-4B DSpark `epoch0_end` 上，origtree（keep-k 扩树 + 全局路径分 \(S\) 打包）ACL 最高，10.145。** 改前沿选择（gold-nearest）、只打包前沿（keep-k frontier）、按局部质量核采样长枝，都在 10.06–10.13，没有超过全局 \(S\)。真正拉开差距的是 pack 预算：N=32 比 N=16 高约 1.0。前 7 层只留 greedy、后面才分叉（spine）掉到 8.4，因为校验是前缀闭合的，浅层没有兄弟就接不回去。

相关：

- 建树协议：[TREE_SPECULATIVE_OFFLINE_EVAL.md](../TREE_SPECULATIVE_OFFLINE_EVAL.md)
- 树 ACL 要过的两道关：[tree_acl_local_path_loss.md](tree_acl_local_path_loss.md)
- 训练 ACL ≠ origtree ACL：[loss_vs_accept_len.md](../developer/loss_vs_accept_len.md)

---

## 1. 共同设定

| 项 | 值 |
|---|---|
| draft | `output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_b15_g20_3ep/checkpoints/epoch0_end` |
| target | Qwen3-4B，温度 0 |
| 数据 | GSM8K 500 条（DeepSpec 抽样，seed=980406） |
| block | 15（`sample_from_anchor=True`，每轮最多 15 个 draft 深度） |
| 默认树 | `--tree-top-k 4 --tree-max-nodes 32` |
| ACL | \(1 + \text{接受的 draft token} / \text{proposal 轮数}\) |

验证沿 packed 树走 target greedy：当前节点的孩子里有 target argmax 就走下去，再加一个 bonus。打包必须前缀闭合。

路径分 \(S=\sum \log q\)，\(q\) 是父节点条件下 draft 的局部概率。全局 top-N 按 \(S\) 降序、浅层优先稳定排序，因此前缀闭合。

层分布诊断只跑了 64 条（1942 棵树），ACL 10.336 **不能**和 500 条主表比。规则与 origtree k=4 N=32 相同。

---

## 2. 测过的规则

当时都在 `build_dspark_tree_proposal` 里改过。这些开关已经从评测入口拆除，代码只保留 origtree（keep-k 扩树 + 全局 \(S\) 打包）。下表是实验时的做法，不是当前 CLI。

| 规则 | CLI | 池子怎么来 |
|---|---|---|
| origtree | `--tree-top-k k --tree-max-nodes N` | 每个 keep-k 父节点长局部 top-\(k\)；下一层前沿仍是 \(S\) 最高的 \(k\) 个。池 \(k+(D-1)k^2\) |
| keep-k frontier | `--tree-pack-frontier-only` | 只把每层 keep-k 前沿放进池，不含未进前沿的兄弟叶子。池 \(D\cdot k\) |
| gold-nearest | `--tree-pack-gold-nearest` | 仍每层扩 \(k\) 个父；下一层选 \(|S_i-S_{\mathrm{gold}}|\) 最近的 \(k\) 个，gold 强制留下 |
| nucleus 0.9 | `--tree-nucleus-mass 0.9` | 每个父节点按局部 \(q\) 取最短前缀使累计质量 \(\ge 0.9\)（最少 1、最多 \(k\)）。丢掉的不进池、也不展开 |
| spine7 | `--tree-spine-greedy-layers 7` | 前 7 层只留 greedy；后 8 层只在 greedy 父上挂 local top-\(k\) 叶子，侧枝不继续 |

---

## 3. 主表（500 条 GSM8K）

相对列是相对 **origtree k=4 N=32**。第 0 步接受是「该深度仍有打包节点的提议上，target 接受该步」的比例。

| 规则 | k | N | ACL | 相对 | 草稿长度 | 第 0 步 % |
|---|---:|---:|---:|---:|---:|---:|
| origtree | 4 | 32 | **10.145** | 0 | 32.0 | 98.6 |
| origtree | 8 | 32 | 10.135 | −0.010 | 32.0 | 98.8 |
| gold-nearest | 4 | 32 | 10.125 | −0.020 | 32.0 | 98.7 |
| nucleus 0.9 | 4 | 32 | 10.066 | −0.079 | 30.7 | 98.1 |
| keep-k frontier | 4 | 32 | 10.064 | −0.081 | 32.0 | 98.6 |
| origtree | 8 | 16 | 9.118 | −1.027 | 16.0 | 97.8 |
| origtree | 4 | 16 | 9.108 | −1.037 | 16.0 | 97.8 |
| origtree | 2 | 16 | 8.980 | −1.166 | 16.0 | 97.1 |
| spine7 + top-3 | 3 | 32 | 8.469 | −1.676 | 31.0 | 92.0 |
| spine7 + top-2 | 2 | 24 | 8.392 | −1.753 | 23.0 | 92.0 |

官方权重 `dspark_qwen3_4b_block7_speculators`、同样 origtree k=4 N=32、`--block-size 15`：ACL **8.050**。那是另一套权重，不和上表比高低。

结果目录都在 `eval_results/`：

```text
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_origtree_k4_n32
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_origtree_k8_frontier120_n32
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_gold_score_k4_n32
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_nucleus09_k4_n32
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_origtree_k4_frontier60_n32
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_origtree_k8_frontier120_n16
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_origtree_k4_frontier60_n16
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_origtree_k2_frontier30_n16
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_spine7_k3_n32
qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_spine7_k2_n24
qwen3_4b_official_dspark_b15_origtree_k4_n32
```

---

## 4. 层分布（origtree k=4 N=32，64 条 / 1942 棵树）

局部 \(q\) 极度右偏。greedy（每树该层 \(\max q\)）平均 0.92→0.87；同层全部孩子的中位数 0.0008→0.076。绝大多数孩子是垃圾，\(S\) 打包已经扔掉了。

| depth | 池/树 | 装入/树 | 占 N | 该层有装入的树 |
|---:|---:|---:|---:|---:|
| 0 | 4 | 1.42 | 4.4% | 100% |
| 1 | 16 | 1.83 | 5.7% | 100% |
| 5 | 16 | 2.54 | 7.9% | 99.8% |
| 8 | 16 | 2.34 | 7.3% | 94.2% |
| 10 | 16 | 2.19 | 6.8% | 85.1% |
| 14 | 16 | 1.70 | 5.3% | 50.5% |

装进 32 的形状是「每层 greedy + 大约 1 个兄弟」，不是浅层灌木。d0 只有 1.42：浅层几乎没有高 \(q\) 兄弟。d14 一半的树装不到：greedy 链的 \(S\) 到深层已经约 \(-3.3\)，名额让给中层备份。完整 15 步 greedy 只大约一半时间还在树上，和 ACL≈10.1 对得上。

原始表：`eval_results/qwen3_4b_ce_topk_atom_fkl_b15_g20_epoch0_layer_stats_k4_n32/gsm8k/layer_stats/`。

---

## 5. 怎么读这些数

**N 是唯一明显随规模变好的旋钮。** k=4 和 k=8 在 N=32 上差 0.01。N=16→32 涨约 1.0。第 17–32 个节点不是垃圾。

**全局 \(S\) 已经在做「丢掉 q≈0 父节点的后代」。** gold-nearest（10.125）几乎等于 origtree。按 \(|S_i-S_{\mathrm{gold}}|\) 选前沿，和直接按 \(S\) 排序高度重合，因为 greedy 链本身 \(S\) 最高。

**不展开的兄弟当叶子，还值 0.08 ACL。** keep-k frontier 10.064、nucleus 10.066，都比 origtree 低约 0.08。origtree 把未进下一层前沿的孩子也放进池，可以当最后一步叶子被接受。nucleus 在 greedy 已 0.92 时只长 1 个孩子，连这片叶子也没了；草稿长度掉到 30.7，第 0 步接受 98.6%→98.1%。

**浅层必须能分叉，而且跳过去的父节点还要能继续长。** spine 前 7 层只有 greedy，第 0 步接受从 98.6% 掉到 **92.0%**，ACL 8.4。校验前缀闭合：第 3 步 greedy 错了，必须当时就有打包好的兄弟，尾部叶子救不回来。层统计看起来像「每层 2 个节点」，但这个兄弟要每一层都在。

逐步接受率（该深度仍有节点的提议上）：

| 深度 | origtree N=32 | nucleus 0.9 | origtree N=16 | spine7 k=3 |
|---:|---:|---:|---:|---:|
| 0 | 0.986 | 0.981 | 0.978 | 0.920 |
| 4 | 0.813 | 0.802 | 0.755 | 0.640 |
| 7 | 0.649 | 0.640 | 0.616 | 0.514 |
| 10 | 0.506 | 0.500 | 0.528 | 0.336 |
| 14 | 0.355 | 0.354 | 0.415 | 0.130 |

N=16 在还装得到的深层上接受率不差，但更少提议能走到那里。spine 从第 0 步就开始掉，后面一直回不来。

**不要从「父亲 q 极低」推出「建树没意义」。** 池子里大部分节点局部 \(q\) 确实接近 0，但打包之后留下来的不是这些节点。有用的叉子是高 \(S\) 前缀上的 local top-k。深层能装进去的，也主要是还活着的 greedy（及近邻）往下长的，不是 q≈0 父节点的孙子。

---

## 6. 不建议再测

- 再调 nucleus 阈值（0.9 已经等价于 frontier-only）
- 再加宽 k 到 8（N=32 上无差）
- spine / 只从 greedy 链长叶
- 强行把 15 步 greedy 都塞进包（d14 一半进不去是 \(S\) 的正确取舍）

---

## 7. 若还要改，动哪根轴

1. **加大 N（最靠谱）。** 直接 origtree k=4、N=48 或 64。Verifier 序列变长，ACL 预期大概还能涨一截，看前向成本。
2. **残差打包，而不是再改长枝。** \(S\) 会优先给 greedy 的孙子（\(0.92\times0.92\gg 0.05\)），所以 d0 只装 1.42。但第 0 步 miss 会丢掉后面约 9 个 token。可在全局 \(S\) 之前给 d0–d8 每层锁 2 个名额（greedy + 局部第 2），剩余再按 \(S\) 填。和 nucleus 相反：浅层兄弟必须进包。
3. **先统计接受路径再改。** 被接受的 token 是 greedy、greedy 的兄弟，还是侧枝延续。若几乎都是同层第 2 名，锁 2 个就够；若侧枝延续多，第 2 名父节点仍要能继续长。

训练侧（gold 局部名次 / 路径分）不在这组评测里，见 [tree_acl_local_path_loss.md](tree_acl_local_path_loss.md)。这组只说明：**在现有 draft \(q\) 上，推理期改打包规则很难再涨 0.1；N 和浅层备份的期权价值才是还没测的轴。**

当前 `scripts/evaluate/dspark_offline_eval.py` 只接受 `--tree-top-k` / `--tree-max-nodes`，建树+打包就是 origtree。
