# CE / FKL 下降但 accept_len / ACL 不动：隔阂在哪

本文对照当前 DSpark 实现与本地 Qwen3-4B 20k CE+FKL 训练日志，说明三套量为什么可以对不上：

1. **训练损失** `ce` + `topk_atom_fkl`
2. **训练指标** `accept_rate` / `accept_len`（日志里的 ACL）
3. **离线评测** origtree `acceptance_length`（GSM8K 等上的 ACL）

结论先写：**CE/FKL 优化的是教师 top-1 / top-16 的似然；训练 accept_len 优化的是全词表 overlap 的前缀连乘；评测 ACL 又是树形 greedy 匹配。三者没有共用同一个目标，所以 CE 掉、ACL 平是代码定义下的预期行为，不是学习率或脚本写错。**

当前默认训练配方（本地 v2 / 29B 同类）：

```text
--loss-fn '{"ce": 1.0, "topk_atom_fkl": 1.0}'   # 29B 上 FKL 权重为 2.0
--per-position-loss-weight deep-exp-decay
--dflash-decay-gamma 8.0                         # 29B block=15 用 20
--confidence-head-alpha 0.0                      # 不把 overlap 送进总损失
# 没有 tv / nla
```

---

## 1. 代码里其实有三套互不等价的量

调用链：`scripts/train.py` → `speculators.models.dspark.metrics.compute_metrics`。

总损失在 `compound_loss` 里按配置加权，再可选地加上 confidence BCE：

```87:112:src/speculators/models/dspark/metrics.py
    loss, term_losses = compound_loss(
        logits, targets, loss_mask, pos_idx, loss_config=loss_config, decay_fn=decay_fn
    )
    ...
        loss = loss + confidence_head_alpha * conf_loss
```

`compute_metrics` 同时算三件不同的事：

| 名字 | 出现位置 | 看什么 | 进不进梯度 |
|---|---|---|---|
| `ce_loss` | `metrics.py:ce_loss` | 教师 **argmax 一个 token** 的 NLL | 是（当前配方） |
| `topk_atom_fkl_loss` | `metrics.py:topk_atom_fkl_loss` | 教师 **top-16 + leftover 一维** 的 FKL | 是（当前配方） |
| `tv_loss` / `nla` | `metrics.py:tv_loss` / `neg_log_acceptance_loss` | 全词表 `1 - ∑ min(q,p)` 或 `-log α` | **否**（当前没开） |
| `accept_rate` | `dspark/metrics.py` | 同一套 `∑ min(q,p)`，只记录 | 否 |
| `accept_len` | 同上 | `1 + ∑_d ∏_{i≤d} α_i` | 否 |
| `full_acc` / `position_*_acc` | `argmax(q)==argmax(p)` | greedy 对错 | 否 |
| origtree ACL | `dspark_offline_eval.py` | 树里匹配 target **argmax 子节点** | 评测 |

训练 `accept_len` 的 docstring 已经写明它是 DSpark 的解析 τ，**不是** CE/FKL：

```150:156:src/speculators/models/dspark/metrics.py
    # Expected accepted draft length per block (DSpark's tau): the cumulative
    # acceptance product summed over draft slots, plus the always-emitted anchor.
    with torch.no_grad():
        per_block_len = accept_prefix.sum(dim=-1) + 1.0
```

---

## 2. 隔阂 A：损失看的支撑 ≪ ACL 看的支撑

### 2.1 CE 只监督一个 token

```191:214:src/speculators/models/metrics.py
def ce_loss(...):
    target_ids = torch.argmax(targets, dim=-1)
    elementwise_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, draft_vocab_size),
        target_ids.reshape(-1),
        reduction="none",
        ...
    )
```

对位置 \(d\)：

\[
\mathcal{L}_{\mathrm{CE}}(d)=-\log q_d(t^\star),\quad t^\star=\arg\max_v p_d(v).
\]

它只要求 \(q(t^\star)\) 变大。下面两种变化 CE 都会下降，但对 overlap 的效果完全相反：

1. **校准已经猜对的样本**：\(q(t^\star)\) 从 0.25 提到 0.50，argmax 不变，`full_acc` 不变。CE 差 \(-\log 0.25+\log 0.50\approx 0.69\)。
2. **从教师也有质量的其它 token 上抢质量**：\(q(t^\star)\) 再涨，但 \(\sum_v\min(q_v,p_v)\) 下降。CE 更好，接受率更差。

投机解码的解析接受率（Leviathan et al. / Chen et al.）是 overlap，不是 top-1 NLL：

\[
\alpha=\sum_v\min(q_v,p_v)=1-d_{\mathrm{TV}}(q,p).
\]

代码里 `tv_loss` 就是 \(1-\alpha\)，`accept_rate` 就是 \(\alpha\)。CE 和它没有一一对应。Pinsker 只给松上界 \(d_{\mathrm{TV}}\le\sqrt{\mathrm{KL}/2}\)：FKL≈0.63 时 TV 上界约 0.56，overlap 下界约 0.44。我们实际 overlap 已经在 0.76，这个界完全绑不住「再降一点 FKL 会不会再涨 overlap」。

### 2.2 FKL 只监督 17 维，而且 leftover 被压成一个原子

```106:129:src/speculators/models/metrics.py
def topk_atom_fkl_loss(...):
    p_sel, top_idx = target_p.topk(k, dim=-1)          # k=16，index 无梯度
    q_sel = draft_q.gather(-1, top_idx)
    p_atom = (1.0 - p_sel.sum(...)).clamp_min(0.0)
    q_atom = (1.0 - q_sel.sum(...)).clamp_min(0.0)
    ...
    return (p_17 * (p_17.log() - q_17.log())).sum(dim=-1)
```

支撑 \(S=\) 教师 top-16。**概率不在 \(S\) 上重归一化**。第 17 维是 leftover 质量之和。

全词表 overlap 可以拆成：

\[
\alpha=\underbrace{\sum_{v\in S}\min(q_v,p_v)}_{\text{FKL 间接管}}+\underbrace{\sum_{v\notin S}\min(q_v,p_v)}_{\text{尾巴 overlap}}.
\]

第 17 维 FKL 只约束

\[
q_{\mathrm{atom}}=\sum_{v\notin S}q_v \;\approx\; p_{\mathrm{atom}}=\sum_{v\notin S}p_v,
\]

不约束质量落在尾巴的**哪些 token** 上。而

\[
\sum_{v\notin S}\min(q_v,p_v)\;\le\;\min(q_{\mathrm{atom}},p_{\mathrm{atom}}),
\]

等号成立当且仅当 \(q,p\) 在 \(S^c\) 上支撑重合。draft 可以把 leftover 随便堆在 \(S^c\) 里教师几乎为零的 token 上：FKL 的原子项仍很小，尾巴 overlap 可以接近 0。

CE 连这 16 个都不管，只盯 \(t^\star\)（通常在 top-16 里）。所以：

```text
CE 支撑     = 1 个 token
FKL 支撑    = 16 个教师头 + 1 个无位置 leftover
ACL / TV    = 全词表逐 token min(q,p)
```

这是损失和 ACL 之间**第一层、也是最硬的隔阂**。

### 2.3 一个可手算的反例

五维玩具分布 \(p=(0.40,0.20,0.15,0.10,0.15)\)：

| draft \(q\) | \(q(t^\star)\) | CE \(=-\log q(t^\star)\) | \(\alpha=\sum\min(q,p)\) |
|---|---:|---:|---:|
| 均匀一点 \((0.25,0.22,0.18,0.15,0.20)\) | 0.25 | 1.39 | **0.85** |
| 把头抬高 \((0.50,0.15,0.12,0.08,0.15)\) | 0.50 | 0.69 | 0.90 |
| 从教师质量上抢 \((0.55,0.10,0.08,0.05,0.22)\) | 0.55 | **0.60** | **0.78** |

第三行 CE 最好，overlap 最差。当前优化器看到的就是 CE+FKL，看不到第三列。

---

## 3. 隔阂 B：deep-exp 把梯度推向深槽，accept_len 却由浅槽连乘决定

### 3.1 训练 ACL 的公式

```91:103:src/speculators/models/dspark/metrics.py
        accept_rate = torch.minimum(draft_p, target_p).sum(dim=-1)  # [1, T]
        accept_blocks = accept_rate.view(num_blocks, block_size)
        accept_prefix = (accept_blocks[:, start_pos:] * draft_mask).cumprod(dim=-1)
```

DSpark `sample_from_anchor=True` 时 slot 0 就是第一个 draft 预测。block 内：

\[
\mathrm{accept\_len}
=1+\alpha_0+\alpha_0\alpha_1+\alpha_0\alpha_1\alpha_2+\cdots+\prod_{i=0}^{B-1}\alpha_i.
\]

对 \(\alpha_0\) 求导，后面每一项都含 \(\alpha_0\)；对 \(\alpha_{B-1}\) 求导，只有最后一项。浅层 overlap 对长度的杠杆远大于深层。

数值（block=7，其余 \(\alpha=0.77\)）：

| 改动 | accept_len |
|---|---:|
| 全槽 0.77 | 3.81（均匀假设；真实浅层更高，见下） |
| 只把 slot0 +0.02 | +0.073 |
| 只把 slot6 +0.10 | +0.021 |
| 七槽都 +0.02 | +0.229 |

深槽抬 10 个点，还不如浅槽抬 2 个点。

本地日志里 overlap 并不是均匀 0.77：greedy acc 从 slot0≈0.88 降到 slot6≈0.68，`accept_rate`（位置平均）≈0.77，连乘后 `accept_len`≈5.17。浅层已经很高，再涨要靠 \(\alpha_0,\alpha_1\)；深槽还有空间，但对连乘贡献小。

### 3.2 损失权重正好反着来

`deep-exp-decay`（对齐 TRPO `deep_slot_reward`）：

\[
w_d=\exp\bigl(-(B-1-d)/\gamma\bigr).
\]

最后一格权重 1，第 0 格 \(\exp(-(B-1)/\gamma)\)。

```349:370:src/speculators/models/metrics.py
    weights = torch.exp(-(last - pos_idx) / g)
```

并且 `loss_function` 用 `loss_mask.sum()` 做分母，**不按 \(w_d\) 再归一化**，所以 \(\gamma\) 会改变 logged CE 的绝对尺度（γ=8 开训 CE≈0.83，γ=4 开训 CE≈0.65，不能横比绝对值）。

| 配方 | \(w_0\) | \(w_{B-1}\) | 浅/深 |
|---|---:|---:|---:|
| 本地旧 20k，γ=4，B=7 | 0.223 | 1.00 | 深槽梯度约 4.5× |
| 本地 v2，γ=8，B=7 | 0.472 | 1.00 | 约 2.1× |
| 29B 旧，γ=7，B=15 | 0.135 | 1.00 | 约 7.4× |
| 29B 现，γ=20，B=15 | 0.497 | 1.00 | 约 2.0× |

梯度更愿意修深槽 CE/FKL（那里 NLL 高、好降），accept_len 却要浅层 \(\alpha\)。γ 从 4 调到 8 只是减轻错位，没有取消。

### 3.3 confidence / TV 目前都不进总损失

`accept_rate` 被 detach 后当 confidence 的 BCE 目标。`confidence-head-alpha 0` 时这项系数为 0，**既不训练 overlap，也不训练 head**。`--no-enable-confidence-head` 在 `from_pretrained` 路径上会被忽略，所以只能靠 alpha=0 把 BCE 从 total 里拿掉。

`tv` / `nla` 实现了、也在 `_LOSS_FN_MAP` 里，当前 `--loss-fn` 没包含它们。训练 ACL 是纯粹的 **monitor**，不是 **objective**。

---

## 4. 隔阂 C：训练 accept_len ≠ 评测 origtree ACL

### 4.1 训练：线性 block + 解析 overlap

- teacher：vLLM 在 PerfectBlend 训练序列上的 logits
- draft：Markov 校正后的 block 分布
- 接受模型：每格独立 \(\alpha_d=\sum\min(q,p)\)，再 cumprod
- 一次前向 unroll `block_size`（本地 7，29B 15），没有树、没有采样

这是「假如按 \(q\) 采样、按拒绝采样接受，期望能走多远」。

### 4.2 线性离线评测（T>0）：拒绝采样，但仍是单路径

`verify_draft_tokens`：

```921:931:scripts/evaluate/dspark_offline_eval.py
        accept_probs = torch.clamp(
            selected_target_probs / selected_draft_probs, max=1.0)
        ...
        accept_mask = (torch.rand_like(accept_probs) < accept_probs)
        accept_prefix_mask = accept_mask.cumprod(dim=1)
        accepted_draft_tokens = int(accept_prefix_mask.sum(dim=1)[0].item())
```

这才是标准投机拒绝采样。期望值接近训练 `accept_len`，但仍有：数据域不同、T=0 vs 训练分布、以及只走一条 sampled 路径。

### 4.3 官方 origtree（当前用来报 ACL）：greedy 树匹配

T=0，`tree-top-k=4`，`tree-max-nodes=32`。`verify_draft_tree` **不用** \(\min(q,p)\)，也不做拒绝采样：

```1075:1101:scripts/evaluate/dspark_offline_eval.py
    next_predictions = target_output.logits[0].argmax(dim=-1).tolist()
    ...
        prediction = int(next_predictions[cursor])
        match = next(
            (
                (child_index, child_token)
                for child_index, child_token in children.get(cursor, ())
                if child_token == prediction
            ),
            None,
        )
```

每层最多 4 个孩子，只要其中一个等于 target **argmax** 就接受，再加一个 bonus token。评测 ACL：

\[
\mathrm{ACL}=1+\frac{\text{num\_accepted\_draft\_tokens}}{\text{num\_proposals}}.
\]

和训练 `accept_len` 同形（1 + 平均接受的 draft token），统计对象完全不同：

| | 训练 `accept_len` | origtree ACL |
|---|---|---|
| 候选宽度 | 1（线性） | k=4，全局 32 节点 |
| 接受规则 | 全词表 overlap / 拒绝采样期望 | greedy：孩子里有没有 target argmax |
| 数据 | PerfectBlend packed | GSM8K / HumanEval / … |
| 温度 | teacher logits 原分布 | T=0 |
| 典型量级（Qwen3-4B） | **5.1–5.3** | GSM8K **~7.2–7.3** |

树把「CE 更会跟 top-1」放大了：线性 overlap 不动时，top-1 校准仍可能让 4 叉树多命中几次 argmax。这解释了为什么训练 ACL 走平，评测 ACL 仍可能略高于官方线性基线。它**不能**反过来说「训练 accept_len 应该跟着 CE 涨」。

---

## 5. 训练日志：CE 掉的是校准，不是接受

来源：`output/dspark_qwen3_4b_perfectblend_20k_ce_topk_atom_fkl_g8_3ep/logs/train_20261130_093114.log`  
窗口均值（解析时用 `train/ce_loss=` 而不是 `loss=`，避免匹配到 `topk_atom_fkl_loss`）。

### 5.1 本轮 γ=8，3 epoch（进行中）

| 窗口 | CE | FKL | accept_rate | accept_len | full_acc |
|---|---:|---:|---:|---:|---:|
| step 0–49 | 0.826 | 0.705 | 0.771 | 5.176 | 0.780 |
| step 900–1070（正在测的权重附近） | 0.768 | 0.640 | 0.762 | 5.103 | 0.779 |
| epoch0 末 100 step | 0.748 | 0.625 | 0.767 | 5.178 | 0.785 |
| epoch1 近端 | 0.753 | 0.627 | 0.764 | 5.151 | 0.783 |

CE −9%，FKL −11%，`accept_len` 在 5.10–5.18 抖动，`full_acc` 几乎不动。

分位置 greedy acc（同一窗口）：

| 窗口 | p0 | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 开训 | 0.883 | 0.845 | 0.811 | 0.773 | 0.747 | 0.715 | 0.681 |
| ~step 986 | 0.880 | 0.844 | 0.810 | 0.774 | 0.743 | 0.716 | 0.683 |
| epoch0 末 | 0.885 | 0.849 | 0.816 | 0.781 | 0.751 | 0.720 | 0.689 |

**决定连乘的 slot0 从 0.883 到 0.885。** CE 下降没有换成更多 top-1 命中，更没有换成更高 overlap。符合「已经对的样本把 \(q(t^\star)\) 抬高」：NLL 掉，argmax 计数不变。

100-step 均值也是同一形态：CE 从 0.83 缓降到 0.73 一带，`accept_len` 在 5.05–5.27 之间来回，没有趋势。

### 5.2 不是这一轮独有

上一轮 20k CE+FKL，γ=4，5 epoch，整段训完：

| 窗口 | CE | FKL | accept_len | full_acc |
|---|---:|---:|---:|---:|
| 开训 50 step | 0.651 | 0.564 | 5.267 | 0.788 |
| step 900–1100 | 0.622 | 0.526 | 5.113 | 0.780 |
| 最后 100 step | 0.574 | 0.482 | 5.251 | 0.793 |

50k FKL×5：CE 0.650→0.598，accept_len 5.26→5.18。  
29B block=15 上也是 CE/FKL 降、训练 accept_len 走平或略降（训练 ACL 还受 γ 过小、浅层权太低放大）。

offline origtree 上 20k FKL epoch0 GSM8K 终值 7.308、官方 7.229；本轮 step986 中途 ~7.27。评测 ACL 的「赢」发生在树 greedy 上，训练曲线上看不到。

---

## 6. 隔阂叠在一起的因果链

```text
优化器只看到  L = w_d * (CE_d + FKL_d)
                 │
                 │  CE_d = -log q(argmax p)          ← 1 token
                 │  FKL_d = KL_17(top-16 + leftover) ← 17 bins，尾巴无位置
                 │  w_d   = exp(-(B-1-d)/γ)          ← 深槽更大
                 ▼
        q(top-1) / q(top-16) 被校准
        full_acc、α_0 几乎不动
                 │
                 ▼
训练 accept_len = 1 + cumprod(全词表 α_d)   ← monitor，无梯度
                 │  浅层 α 决定长度
                 ▼
评测 origtree ACL = 1 + 树 greedy 命中数/轮
                 │  k=4 放大 top-1，数据域也不同
                 ▼
日志：CE↓  ACL_train→  ACL_eval 可能略高
```

三层各挡一层：

1. **目标函数层**：没优化 TV / NLA，优化了 CE+FKL。
2. **位置层**：权重鼓励深槽，ACL 需要浅槽。
3. **指标层**：训练 ACL 是线性 overlap 期望，报的 ACL 是 origtree greedy。

任何一层单独成立，都足够让「CE 降、ACL 平」出现。当前配方三层同时在。

---

## 7. 若要对齐，该动哪一层（尚未改代码）

按「想让哪条曲线动」选，不要混用指标当反馈。

**只关心 origtree ACL（现在的对外数字）**  
训练 `accept_len` 不是代理。继续 CE（顶多加一点 FKL）是合理的，因为它直接推 target argmax；应用树宽 k=4 把 top-1 校准放大。不要用训练 ACL 早停。

**想让训练 `accept_len` 跟着动**  
必须把 overlap 放进损失，例如 `"tv": 1` 或 `"nla": 1`（NLA 在 overlap 低时梯度是 TV 的 \(1/\alpha\)）。CE 可留作浅层稳定项，但权重不宜压过 TV。同时把 `deep-exp-decay` 改浅或改大 γ，让 \(w_0\) 不要远小于 1。confidence BCE 只拟合 \(\alpha\)，**不会**提高 \(\alpha\)。

**想让 FKL 少伤害尾巴 overlap**  
`topk_atom_fkl` 的 leftover 原子是有偏的；要对齐 TV，要么加 TV 项，要么不要把 leftover 压成一维。

**不要做的**：把训练 `accept_len` 和 origtree ACL 画在同一坐标当「没涨 / 涨了」；以及用 logged CE 横比不同 γ（分母不包含 \(w_d\)）。

---

## 8. 相关代码索引

| 文件 | 内容 |
|---|---|
| `src/speculators/models/metrics.py` | `ce_loss`, `topk_atom_fkl_loss`, `tv_loss`, `neg_log_acceptance_loss`, `deep_exp_loss_decay`, `compound_loss` |
| `src/speculators/models/dspark/metrics.py` | `accept_rate` / `accept_len` / confidence BCE / 分位置 acc |
| `scripts/evaluate/dspark_offline_eval.py` | 线性拒绝采样 vs origtree greedy 树 |
| `scripts/train_20k_dspark_ce_topk_atom_fkl_g8_3ep.sh` | 本地当前配方 |
| `examples/train/dspark_telechat4_29b_ce_topk_atom_fkl.sh` | 29B 配方（FKL×2, γ=20, B=15） |
| `tests/unit/models/test_dspark_metrics.py` | 完美匹配时 accept_len = 1+block（含 anchor） |
