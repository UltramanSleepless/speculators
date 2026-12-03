# block=15 上 accept_len 下降：topk_atom_fkl 的死区

Telecom-29B、block=15 的 CE + `topk_atom_fkl` 训练里，CE / FKL 在降，训练 `accept_len` 在缩短。原因不是「完全不重叠时 forward KL 在数学上拉不动」，而是当前实现对教师 top-16 先 `softmax` 再 `clamp_min(1e-5)` 再 `log`。学生在这 16 个 token 上的概率一旦低于 `1e-5`，这项的 logit 梯度变成 0。

`CE` 不受这个 clamp 影响，但它只拉教师的一个 argmax。top-16 里其余 15 个词，CE 不看，FKL 又没有梯度。深槽就停在脱开的分布上。`deep-exp`（block=15、γ=20）还把这些深槽权得更重，于是全词表 overlap 的前缀连乘变短。

这和 [CE / FKL 下降但 accept_len 不动](../developer/loss_vs_accept_len.md) 是两层事。那篇说的是目标函数本来就不优化 overlap。这篇说的是：即便只想把学生拉回教师 top-16，当前 FKL 在已经脱开的位置上也做不到。

29B 配方（`examples/train/dspark_telechat4_29b_ce_topk_atom_fkl.sh`）：

```text
--loss-fn '{"ce": 1.0, "topk_atom_fkl": 2.0}'
--per-position-loss-weight deep-exp-decay
--dflash-decay-gamma 20.0          # slot0 ≈ exp(-14/20) ≈ 0.50，slot14 = 1
--block-size 15
--confidence-head-alpha 0.0
```

图上的 `loss` 约等于 `ce + 2 * topk_atom_fkl`，和这个权重一致。

---

## 1. 现象

Telecom-29B gold_tree bs15，20-step median，step 0→33621，epoch=2。

| | 开训 <200 step | 末 200 step | 最新 val（step 26391） |
|---|---:|---:|---:|
| accept_len | 7.540 | 7.294 | 7.057 |
| accept_rate | 0.687 | 0.667 | 0.652 |
| full_acc | 0.709 | 0.705 | 0.687 |
| ce_loss | 1.083 | 1.054 | 1.117 |
| topk_atom_fkl | 0.938 | 0.893 | — |

验证集分位置 greedy acc：`p0 = 0.886`，`p14 = 0.543`，15 个槽的均值 `0.687`。深槽没有全灭，但比浅槽差一截。脱开的是其中一部分位置，不是每个深槽。

---

## 2. 死区在哪

```119:129:src/speculators/models/metrics.py
    draft_q = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    target_p = torch.nn.functional.softmax(targets, dim=-1, dtype=torch.float32)
    ...
    q_sel = draft_q.gather(-1, top_idx)
    ...
    q_17 = torch.cat([q_sel, q_atom], dim=-1).clamp_min(_EPS)
    return (p_17 * (p_17.log() - q_17.log())).sum(dim=-1)
```

`_EPS = 1e-5`。`q < 1e-5` 时 `clamp_min` 把该元素变成常数，`-p log q` 对这条 logit 的反传是 0。

不 clamp 的话，forward KL 对 logit 的梯度大约是 `-p`：`-p/q` 再乘 softmax 雅可比里的 `q`，`q` 消掉，概率多小都还剩 `-p`。clamp 把 `-p/q` 这一支掐掉之后，消不掉的那一项不存在了，梯度就没了。

`CE` 走的是 `log_softmax`，不经过这个 clamp。教师 argmax 上的梯度在 `q → 0` 时仍约是 `-1`。所以「完全不重叠就完全拉不回来」只对当前的 `topk_atom_fkl` 成立，对 CE 的那一个 token 不成立。

---

## 3. 梯度实测

词表 32、教师 top-16 质量 `0.978`、atom `0.022`、argmax 在 token 0。学生把质量放在 token 31 上。数字是玩具分布上的 logit 梯度，不是 29B 日志。

完全不重叠（学生在教师 top-16 上的质量和约 `1e-5`）：

| 损失 | loss | 教师 argmax 上的 logit 梯度 |
|---|---:|---:|
| 当前 `topk_atom_fkl`（clamp 后再 log） | 9.43 | `~0`（`1.9e-8`） |
| 头 16 维改走 `log_softmax` | 11.86 | `-0.56` |
| `CE` | 14.00 | `-1.00` |
| `TV` | 1.00 | `~0`（`-8e-7`） |
| `NLA`（`-log α`，α 同样 clamp 到 `1e-5`） | 10.44 | `-0.028` |

学生在教师 argmax 上已有 `q ≈ 1e-3`（还在阈值上面）：

| 损失 | loss | 教师 argmax 上的 logit 梯度 |
|---|---:|---:|
| 当前 `topk_atom_fkl` | 6.85 | `-0.56` |
| 头 16 维走 `log_softmax` | 10.40 | `-0.56` |
| `TV` | 0.999 | `-0.001` |
| `NLA` | 6.91 | `-1.00` |

两行对照：

- 低于 `1e-5` 时，现行 FKL 和 `TV` 都拉不动。`NLA` 只剩一条很弱的梯度。`CE` 和改过的 FKL 还在。
- 回到 `1e-3` 之后，现行 FKL 自己就有 `-0.56`。这时 `NLA` 约 `-1`，可以用来抬全词表 overlap。`TV` 的 logit 梯度仍只有 `O(q)`，深槽上很弱。

`TV` / `NLA` 救不了已经脱开的位置。它们对 logit 的梯度和 `q` 同阶；`NLA` 在 overlap 低于 `1e-5` 时还被自己的 `clamp_min` 再掐一次。

---

## 4. 怎么救

两步，不要并成一次改损失权重。

**第一步：把脱开的深槽拉回教师 top-16。** 头 16 维用 `log_softmax` 取 `log q`，atom 仍是 `1 - sum(q_sel)`。学生完全不在 top-16 上时 atom 接近 1，atom 这项的 log 没有死区；死的是头 16 维。

```python
log_q = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
target_p = torch.nn.functional.softmax(targets, dim=-1, dtype=torch.float32)
p_sel, top_idx = target_p.topk(k, dim=-1)
log_q_sel = log_q.gather(-1, top_idx)
q_sel = log_q_sel.exp()
p_atom = (1.0 - p_sel.sum(dim=-1, keepdim=True)).clamp_min(0.0)
q_atom = (1.0 - q_sel.sum(dim=-1, keepdim=True)).clamp_min(_EPS)
head = (p_sel * (p_sel.clamp_min(_EPS).log() - log_q_sel)).sum(dim=-1)
atom = (p_atom * (p_atom.clamp_min(_EPS).log() - q_atom.log())).sum(dim=-1)
return head + atom
```

改完之后，原来被截成常数的位置会贡献真实的大损失（玩具例子里 9.43 → 11.86，29B 上会更大）。开头几步梯度比现在大。学习率先保持 `3e-5`。新旧 `topk_atom_fkl` 曲线不能横比：旧曲线在死区上是被 clamp 截断的数。

这一步只恢复「盖住教师 top-16」的梯度。leftover 仍是一维原子，不管尾巴落在哪些 token 上。全词表 overlap / `accept_len` 不会因此自动涨。

**第二步：质量回到教师支撑上之后，再加 `TV` 或 `NLA`。** 目标是 `accept_len` 时用这一步。`NLA` 在 `q ≈ 1e-3`、overlap 还没掉到 `1e-5` 以下时梯度约 `-1`，比裸 `TV` 适合深槽。`CE` 留作浅槽的 argmax 稳定项，权重要小于 overlap 项。

不要做的：

- 用温度 0 把数据 regenerate 一遍。评测温度 0 只改解码；训练里的教师分布是写好的 token 上、原始 logits 的 softmax。换一批贪心文本不修这个 clamp。
- 在学生还完全脱开时只加 `TV`。那时候它的 logit 梯度也是 0。
- 把训练 `accept_len` 和 origtree ACL 放在同一条曲线上判断这次修改有没有用。

---

## 5. 和 accept_len 缩短的关系

`accept_len = 1 + Σ_d Π_{i≤d} α_i`，`α` 是全词表 `Σ min(q, p)`。block=15 时连乘链更长，浅槽的 `α` 掉一点，后面的乘积一起掉。

γ=20 时 slot 0 的损失权重约 `0.50`，slot 14 是 `1`。死区又集中在深槽。这些位置上的 FKL 是常数，优化器就去降还重叠着的位置的 CE / FKL：把质量从教师也有概率的别的词搬到 argmax 上。CE 和 FKL 下降，overlap 下降，连乘出来的 `accept_len` 从 `7.54` 收到 `7.29`。

验证集 `p14 = 0.543` 说明深槽 argmax 仍有一半是对的，平均 FKL `0.9` 也远没到玩具例子里的饱和值 `9.4`。死区是一部分位置，不是整条曲线。救的是已经脱开的那部分；还重叠的位置继续用现在的损失即可。
