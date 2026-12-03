# 投机解码：只改训练策略的算法

本文只讨论 **不改 draft 结构、不改推理流程** 的训练侧方法：换损失、换位置权重、换监督范围、换数据来自哪条轨迹。
架构论文（EAGLE / DFlash / DSpark / P-EAGLE / Medusa）不在这里展开。

全文共用第一节的数值例子。后面每个方法都回答同一句话：**在这个 block 上，它会监督谁、怎么加权、梯度往哪推。**

对应 PDF 都在本目录，文件名是 `arxiv号_短标题.pdf`。

---

## 1. 贯穿全文的例子

### 1.1 推理时发生了什么

一轮投机解码：draft 提出 \(\gamma=3\) 个 token，target 从左到右验证，**第一次拒绝之后整段后缀作废**。

速度由接受长度 \(L\) 决定（不含 bonus token）：

\[
\mathbb{E}[L]=\sum_{k=1}^{\gamma}P(L\ge k).
\]

\(L\ge k\) 当且仅当前 \(k\) 个 draft token 都通过验证。位置 3 再准，只要位置 2 拒了也没用。

两种常见验证：

| 模式 | 接受条件 | 单步接受率 |
|---|---|---|
| **Greedy** | \(\arg\max q=\arg\max p\) | \(a^{\mathrm{greedy}}=q(t^\star),\ t^\star=\arg\max p\) |
| **Sampling** | 拒绝采样 \(\min(1,p(y)/q(y))\) | \(a=\sum_v\min(p_v,q_v)\) |

本仓库日志里的 `accept_rate` / 解析 `accept_len` 用的是 sampling 的 overlap；离线 origtree ACL 更接近 greedy 前缀匹配。二者本来就不是同一个量。

### 1.2 词表、分布、谁对谁错

词表 \(\{A,B\}\)。位置 1 的前缀 \(h\) 固定。位置 2、3 的分布取决于前缀走了哪条分支。

**位置 1**（前缀 \(h\)）

| token | 教师 \(p\) | 学生 \(q\) |
|---|---:|---:|
| A | 0.70 | **0.55** |
| B | 0.30 | 0.45 |

- 教师 greedy：\(t^\star=A\)
- 学生 greedy：也是 \(A\) → **greedy 接受**
- sampling overlap：\(\alpha_1=\min(0.70,0.55)+\min(0.30,0.45)=0.85\)

**位置 2 | 前缀 \(hA\)**（教师 gold 会走这里）

| token | \(p\) | \(q\) |
|---|---:|---:|
| A | 0.20 | **0.60** |
| B | 0.80 | 0.40 |

- 教师 greedy：\(B\)
- 学生 greedy：\(A\) → **greedy 拒绝**
- \(\alpha_2(hA)=0.20+0.40=0.60\)

**位置 2 | 前缀 \(hB\)**（sampling 时位置 1 接受 \(B\) 才会到）

| token | \(p\) | \(q\) |
|---|---:|---:|
| A | 0.90 | 0.50 |
| B | 0.10 | 0.50 |

- \(\alpha_2(hB)=0.50+0.10=0.60\)

**位置 3 | 前缀 \(hAB\)**（教师 gold 轨迹的第三步）

| token | \(p\) | \(q\) |
|---|---:|---:|
| A | 0.40 | 0.50 |
| B | 0.60 | 0.50 |

- 教师 greedy：\(B\)，\(\mathrm{CE}=-\log 0.50=0.693\)
- \(\alpha_3(hAB)=0.90\)

### 1.3 三条轨迹，方法看的不是同一条

```text
教师 gold（offline SFT 默认看到的）:  A → B → B
学生 greedy（推理 greedy 真会提出的）:  A → A   ✕ 在 k=2 拒掉，位置 3 根本不会被验证
sampling 的接受质量:                 每步 overlap，且下一步的前缀是「被接受的 token」不是教师 token
```

```mermaid
flowchart LR
  h["前缀 h"] --> p1["位置1  q 选 A<br/>教师也是 A  ✓"]
  p1 --> p2["位置2  q 选 A<br/>教师要 B  ✕ k*=2"]
  p2 -.-> p3["位置3  推理看不到<br/>CE 默认仍在训"]
```

记住三个数，后面反复用：

| 量 | 位置 1 | 位置 2（\(hA\)） | 位置 3（\(hAB\)） |
|---|---:|---:|---:|
| \(\mathrm{CE}=-\log q(t^\star)\) | \(-\log 0.55=0.598\) | \(-\log 0.40=0.916\) | \(-\log 0.50=0.693\) |
| \(\mathrm{FKL}=D_{\mathrm{KL}}(p\|q)\) | 0.047 | 0.335 | — |
| overlap \(\alpha\) | 0.85 | 0.60 | 0.90 |
| greedy 对错 | 对 | **错（首次失败）** | 未验证 |

默认 DFlash 式衰减 \(\gamma=7\)：\(w=(1.00,\ 0.867,\ 0.751)\)。
CE 总损失大约 \(1.00\cdot 0.598+0.867\cdot 0.916+0.751\cdot 0.693 \approx 1.91\)，**位置 3 仍占约 27%**，尽管推理到不了那里。

---

## 2. 基线：token 级模仿

### 2.1 CE / Forward KL

CE（本仓库 `ce_loss`）只拉教师 argmax：

\[
\mathcal{L}_{\mathrm{CE}}(k)=-\log q_k(t^\star_k).
\]

FKL 拉整分布：\(\sum_v p(v)\log(p(v)/q(v))\)。本仓库默认配方是 `ce + topk_atom_fkl`：FKL 只打教师 top-16 再加一个 leftover 原子。

**在例子上：**

- 位置 1：CE 把 \(q(A)\) 从 0.55 再往上推。这对 greedy 有用（已经对了，再自信一点），对 sampling 也有用（\(A\) 上 \(q<p\)，提高 \(q(A)\) 能涨 overlap）。
- 位置 2：CE 要 \(q(B\mid hA)\) 从 0.40 往上。但推理 greedy 在这里已经错了；就算训好了位置 3，这一轮也用不上。
- 位置 3：gold 路径上的 \(B\) 仍在出梯度。

CE 掉、ACL 不动，往往就是这种：**gold 轨迹上的似然在涨，推理前缀在 \(k^\star\) 就断了。** 详见 [loss_vs_accept_len.md](../developer/loss_vs_accept_len.md)。

### 2.2 DistillSpec（2310.08461）

不改结构，改两件训练选择：

1. **数据从哪来**：用 draft 自己 rollout 的 on-policy 状态，而不是只吃教师轨迹。
2. **散度怎么选**：greedy 更吃「打中 \(t^\star\)」的目标；sampling 更吃 overlap / TV。

**在例子上：**  
offline CE 一直在 \(hA\) 上练位置 2 的 \(B\)。但 draft greedy 提出的是 \(A\)，真正的 on-policy 状态是 \(hA\) 之后「我刚说了 A、被拒了」——DistillSpec 认为这种状态才该出现在训练集里。散度若仍用 FKL，位置 1 会继续覆盖教师全分布（包括不大可能被接受的 \(B\)）；若改 TV，则直接加 overlap。

### 2.3 HASS Top-K（2408.15766）

\[
\mathcal{L}_{\mathrm{Top}\text{-}K}=-\sum_{x\in\Omega_K}p(x)\log q(x),
\]

\(\Omega_K\) 是教师概率最高的 \(K\) 个 token。比 CE 多看几个教师高峰，比全词表 FKL 更盯「解码真正会用到的质量」。

**在例子上（词表只有 2，\(K=1/2\) 退化）：**

- \(K=1\)：\(-p(A)\log q(A)=0.70\times 0.598=0.418\)。注意带了 \(p(A)\)，比 CE 更轻（CE 不乘 \(p\)）。
- \(K=2\)：变成 soft-label 交叉熵 \(H(p,q)=0.658\)。

真实词表上 \(K=5\) 时，HASS 接近本仓库 `topk_atom_fkl` 的意图，但 HASS **不**把剩余质量收成一个 atom，也没有 `clamp_min(1e-5)` 那种死区。HASS 另外还有 **harmonized context alignment**：训练时让 draft 看到自己 unroll 出的前缀，减轻 train/decode 上下文不一致。这已经碰到「数据策略」，和 EAGLE-3 的 training-time test 同类。

---

## 3. 单步接受率：TV / NLA / LK

Sampling 下一轮能走多远，第一步就取决于 overlap \(\alpha=\sum_v\min(p,q)=1-\mathrm{TV}(p,q)\)。

### 3.1 TV 与 NLA（LK Losses，2602.23881）

\[
\mathcal{L}_{\mathrm{TV}}=1-\alpha,\qquad \mathcal{L}_{\mathrm{NLA}}=-\log\alpha.
\]

NLA 的梯度是 \(\frac{1}{\alpha}\nabla\mathrm{TV}\)：overlap 很低时把 TV 的小梯度放大，冷启动更好。\(p\) 是 one-hot 时 NLA 退化成 CE。

本仓库已实现：`tv`、`nla`、`lk_hybrid`。当前默认配方 **没开**。

**在例子位置 1：** \(\alpha=0.85\)，\(\mathrm{TV}=0.15\)，\(\mathrm{NLA}=0.163\)。  
CE 只在乎 \(q(A)\)；TV 同时在乎「不要在教师质量低的 \(B\) 上比教师更高」。现在 \(q(B)=0.45>p(B)=0.30\)，多出来的 0.15 正好全部是 overlap 缺口。TV 会把这部分质量从 \(B\) 搬回 \(A\)。

位置 2（\(hA\)）：\(\alpha=0.60\)。CE 只加 \(q(B)\)；TV 认为 \(q(A)=0.60\) 里有 0.40 是浪费（教师只有 0.20），同样要搬。

### 3.2 LK hybrid

\[
\lambda=\exp(-\eta\cdot\mathrm{sg}[\alpha]),\qquad
\mathcal{L}=\lambda\,\mathrm{KL}(p\|q)+(1-\lambda)\,\mathrm{TV}.
\]

论文默认 \(\eta=3\)。overlap 低 → \(\lambda\to 1\) 靠 KL 拉回来；overlap 高 → \(\lambda\to 0\) 改优化接受率。

**在例子位置 1：** \(\lambda=e^{-3\times 0.85}=0.078\)，已经几乎是纯 TV：

\[
\mathcal{L}=0.078\times 0.047+0.922\times 0.15=0.142.
\]

位置 2 overlap 0.60，\(\lambda=e^{-1.8}=0.165\)，还留一点 KL。这就是「先用 KL 救活、再用 TV 对准 ACL」在这个 block 上的具体配比。

### 3.3 TVD++（2403.00858）

把 TV 写成对词表的 policy-gradient，再用 advantage 归一化（减均值、除标准差），让低于平均 overlap 贡献的 token 得到负奖励。逻辑仍是单步 overlap，只是梯度估计更稳。例子上优化目标与 TV 同类，不重复展开。

---

## 4. 位置监督：谁该出梯度

固定衰减假设「越早越重要」，但对 **这一条样本** 的首次拒绝点一无所知。

### 4.1 固定衰减（EAGLE \(0.8^{k-1}\) / DFlash \(e^{-(k-1)/\gamma}\)）

例子 \(\gamma=7\)：\(w=(1.00,\ 0.867,\ 0.751)\)。  
位置 3 推理不可达，仍拿 0.751。deep-exp（本仓库 29B 配方把深槽权得 **更重**）会进一步放大这个错位。

### 4.2 VAT（2608.30135）

每步用当前 \(p,q\) **模拟顺序验证**，得到首次拒绝点 \(k^\star\) 和标签 \(v_k\)（\(k^\star\) 之后全是 0）。两件事：

1. **Verification head**：用 draft 隐状态预测 \(v_k\)，BCE。推理可丢弃，梯度留在 draft 里。
2. **Verification-adaptive weighting**：\(k<k^\star\) 的位置权重打满 1；从 \(k^\star\) 起重新挂上原来的衰减。

**在例子上：** 学生 greedy 轨迹 \(A,A,\ldots\)，教师 \(A,B,\ldots\)，\(k^\star=2\)，\(v=(1,0,0)\)。

| 位置 | 固定衰减 | VAT 权重 | 含义 |
|---|---:|---:|---|
| 1 | 1.00 | **1.00**（且 \(k<k^\star\)，保持满权重） | 已接受，必须稳住 |
| 2 | 0.867 | **1.00**（当成新的衰减原点 \(w_1\)） | 首次失败，全力修 |
| 3 | 0.751 | 0.867（\(w_2\)） | 仍给一点，但比固定衰减更承认「这是失败点之后」 |

verification head 在位置 1 学「会过验证」，在位置 2、3 学「过不去」。CE 本身还在，只是被这套权重和辅助头拧到验证过程上。

### 4.3 Spec-AUF（2607.01893）

比 VAT 更狠：不引入辅助头，**直接把 CE 的支撑截到 draft 自己预测的首次失败**。失败点之后的 gold token 不再进损失。论文还观察到：一旦这样截断，再叠指数衰减 empirically 几乎没作用。

**在例子上：** 首次失败在位置 2 → 监督 \(\{1,2\}\)，**丢掉位置 3 的 0.693**。

和 VAT 的差别：VAT 位置 3 还留衰减后的 CE + 拒绝标签；AUF 位置 3 梯度为零。对 mask 块 drafter（没有「已接受前缀」的输入通道）这很关键——它没法像 AR draft 那样 teacher-force 到失败点之后的条件分布，只能在损失侧假装「只关心会验到的前缀」。

### 4.4 DScout 的损失分解（2610.23935）

把位置损失拆成三因子：要不要计入（inclusion）、多重（weighting）、预测得对不对（prediction）。再配 mixed-horizon 和 intra-block unmasking。思想仍是：**监督范围和权重要跟着「会不会成为被验证的前缀」走**，而不是对满 block 均匀 CE。

**在例子上：** inclusion 应把位置 3 降权或关掉（和 AUF 同向）；weighting 应提高位置 2（和 VAT 同向）；prediction 仍可以是 CE。DScout 额外还用这套分解去选推理 block 大小，那部分已经超出纯训练。

---

## 5. 块级 EAL：连乘、分支、无偏估计

单步 TV 优化的是 \(P(L\ge 1)\) 的一块。真正的 \(\mathbb{E}[L]\) 是前缀存活概率的和，位置之间 **不独立**：被接受的 token 会成为下一步的前缀。

### 5.1 Greedy EAL（2609.24150）

\[
a_k^{\mathrm{greedy}}=q_k(t^\star_k),\qquad
\mathbb{E}[L]=\sum_{k=1}^{\gamma}\prod_{i=1}^{k}a_i^{\mathrm{greedy}}.
\]

**在例子上（只看 gold 前缀上的 greedy）：**

\[
a_1=q(A)=0.55,\quad a_2=q(B\mid hA)=0.40,\quad \mathbb{E}[L]\approx 0.55+0.55\times 0.40=0.77.
\]

位置 3 乘上 \(0.40\) 之后贡献更小。最大化 greedy EAL ≈ 拉长「连续打中教师 argmax」的前缀，和 CE 同方向，但 **自动按前缀乘积降权后缀**，不会像固定 CE 那样把位置 3 权到 0.75。

### 5.2 WTV（同一篇）

Sampling 下把每步 overlap 连乘：

\[
\widetilde{J}_{\mathrm{WTV}}=\mathbb{E}_{y\sim p}\Big[\sum_{k=1}^{\gamma}\prod_{i=1}^{k}\alpha_i(h_i)\Big].
\]

\(\gamma=2\) 时：\(\alpha_1+\alpha_1\,\mathbb{E}_{y_1\sim p}[\alpha_2]\)。

**在例子上：** \(\alpha_2(hA)=\alpha_2(hB)=0.60\)，所以

\[
\widetilde{J}=0.85+0.85\times 0.60=1.36.
\]

两条分支的 \(\alpha_2\) 碰巧相等，WTV 没有暴露偏差。加权 WTV 还会按「这个位置有多大概率是一轮验证的起点」再乘一次，避免把序列中间每个 token 都当成新 round 的起点。

### 5.3 REAL（2611.14399）：WTV 的协方差漏洞

真 EAL 不是「边际 overlap 连乘」，而是按 **propose-and-accept 质量** \(m(v)=\min(p(v),q(v))\) 走分支：

\[
J=\alpha_1+\sum_v m_1(v)\,\alpha_2(hv).
\]

WTV 用 \(p(v)\) 平均下一步，真目标用 \(m(v)\)。差等于 \(\mathrm{Cov}_p(b,\alpha_2)\)，其中 \(b=\min(1,q/p)\)。协方差可正可负，**梯度甚至能反号**。

本例 \(m(A)=\min(0.70,0.55)=0.55\)，\(m(B)=0.30\)，\(\alpha_2\) 两分支都是 0.60，所以 \(J=\widetilde{J}=1.36\)。要把差别看出来，只改位置 2——这是同一例子的一个变体，位置 1 不动：

| 前缀 | \(\alpha_2\) |
|---|---:|
| \(hA\) | \(0.10+\theta\) |
| \(hB\) | \(1.10-\theta\) |

（REAL 论文的反例；\(q_2\) 两边共用 \(\theta\)。）

真目标 \(J_2=0.86+0.20\theta\)（涨 \(\theta\) 更好，因为接受质量更多堆在 \(A\) 分支）。  
WTV \(\widetilde{J}=1.02-0.12\theta\)（降 \(\theta\) 更好）。  
\(\theta=0.5\) 时两个目标数值相等，梯度相反。

REAL 的做法：在教师轨迹上用 path weight \(b_i=\min(1,q_i/p_i)\) 重加权，再把每项最后一步换成 \(a_k\)（Rao–Blackwell）降方差，外加一点 CE 稳住。只改损失。参考实现：[King-ty/speculators `real-loss`](https://github.com/King-ty/speculators/tree/real-loss)。

### 5.4 VSD（2602.05774）

把整条 draft 路径当成隐变量，最大化「这条路径被 target 接受」的边际概率，得到 ELBO：一项鼓励高接受路径，一项让 \(q\) 别离 \(p\) 太远。用 EM 从「oracle 过滤后的后验」采样路径。

**在例子上：** greedy 路径 \(A{\to}A\) 会在 \(k=2\) 被拒，路径效用低；\(A{\to}B\) 能过位置 2。VSD 提高后一条路径的质量，而不是分别最小化两个位置的 CE。它优化的是 **路径级** 接受，不是 token 级模仿。

### 5.5 DBLast 的接受导向项（2608.05448）

独立块假设在随机解码下会碎。损失侧用 importance ratio 和后缀接受长度，直接打 \(\mathbb{E}[L]\)。结构上还有低秩位置依赖（那部分不算纯训练策略）。只看损失：和 REAL/WTV 一样改目标，但是为 diffusion 块 + 高熵采样设计的。

---

## 6. 数据策略：offline 轨迹 vs draft 自己的错

前面改的是「同一条 gold 序列上损失长什么样」。下面改的是 **训练样本从哪条轨迹来**。

### 6.1 Draft-OPD（EMNLP 2026）

SFT 吃教师轨迹，推理评的是 draft 自己提出的块 → ACL 很快平台。Draft-OPD：

1. 用 target 帮忙把序列续完（稳定）；
2. 从验证暴露的错误位再 draft 一遍（保留 on-policy 误差）；
3. **接受位 Forward KL**，**拒绝位 Reverse KL**，拒绝位再按 \(\gamma^{k-1}\) 衰减。

**在例子上：**

- 接受集：位置 1 的 \(A\)。FKL 很小（0.047），微调覆盖教师分布。
- 拒绝集：位置 2 的学生模式 \(A\)。RKL \(D_{\mathrm{KL}}(q\|p)\) 惩罚「学生自以为是、教师不同意」的峰——这里就是 \(q(A)=0.60\) vs \(p(A)=0.20\)。
- 不会在位置 3 的 gold \(B\) 上花大力，因为这一轮验证从来没走到。

这和 CE 完全相反：CE 在位置 2 拉 \(q(B)\)（教师 token），RKL 在位置 2 压 \(q(A)\)（学生自己的错）。

### 6.2 SpecOPD（2611.02846）

顺序 draft–verify rollout 太慢。在 reference anchor 上 **并行抽多条独立 branch**，打包成树，用 target 前缀计算共享，损失用 E2E-TV（块级 overlap 连乘那一类）。

**在例子上：** 从 \(h\) 不只生成 gold \(A{\to}B{\to}B\)，还并行生成学生政策下的 \(A{\to}A\)、甚至 \(B{\to}\ldots\)。每条 branch 都按自己的接受前缀算 TV/EAL，训练吞吐按论文可到顺序 OPD 的十几倍。

### 6.3 Carryover 的训练规程（2609.14717）

推理时拒绝位的 target hidden 被扔掉。Carryover 把它当临时 KV 喂给下一轮 draft。为了让训练见过这种「拒绝态」，用 **parallel draft–verify–draft**：先平行 draft，模拟验证，再在拒绝态上 draft 一次。多了一个区分拒绝态的 embedding，但主干仍是同一套 drafter。

**在例子上：** \(k=2\) 拒绝后，target 其实已经算过「\(A\) 这条错误续」的隐状态。下一轮不是只从 \(hA\)（接受前缀）开始，而是让 draft 看着这次失败的表征再提案。纯 CE 永远看不到这个状态。

---

## 7. 同一例子上的对照

假设本轮学生 greedy 为 \(A{\to}A\)，\(k^\star=2\)。下表是「这个方法会不会给该位置梯度、推的是什么」。

| 方法 | 位置 1（已接受 \(A\)） | 位置 2（首次失败） | 位置 3（不可达） |
|---|---|---|---|
| CE + 固定衰减 | 拉 \(q(A)\)，权 1.00 | 拉 \(q(B)\)，权 0.87 | **拉 \(q(B)\)，权 0.75** |
| HASS Top-K | 拉教师 top-K | 同左 | 同左（仍满 block） |
| TV / LK hybrid | 把多余的 \(q(B)\) 搬回 \(A\) | 把多余的 \(q(A)\) 搬去 \(B\) | 仍对 gold 前缀做 overlap |
| Greedy EAL | 拉 \(q(A)\) | 拉 \(q(B)\)，但乘上 \(q(A)\) 降权 | 再乘 \(q(B\mid hA)\)，贡献很小 |
| WTV / REAL | 拉 \(\alpha_1\) | 按分支质量拉 \(\alpha_2\)（本例两分支相同；REAL 在分支 \(\alpha_2\) 不同时会和 WTV 分道） | 前缀乘积 |
| VAT | 满权重 + 「会过验证」 | **满权重** + 「过不去」 | 衰减后的 CE + 拒绝标签 |
| Spec-AUF | 留 | 留（截到失败点） | **丢掉** |
| Draft-OPD | 接受位 FKL | **拒绝位 RKL 压 \(q(A)\)** | 基本不训 gold 后缀 |
| SpecOPD | 多 branch 上的 E2E-TV | 包括 \(A{\to}A\) 这条 on-policy 失败支 | 各支自己的前缀 |

一句话对照：

- **CE 家族**：在教师轨迹上做似然，不管这一轮验证走多远。
- **TV / LK**：在每个位置做 overlap，仍通常落在教师前缀上。
- **EAL / WTV / REAL**：把「前缀连乘 / 分支质量」写进损失。
- **VAT / AUF**：用模拟出来的 \(k^\star\) 改权重或截断支撑。
- **OPD 家族**：把训练数据改成 draft 自己会踩到的接受/拒绝位。

---

## 8. 和本仓库当前配方

默认接近：

```text
--loss-fn '{"ce": 1.0, "topk_atom_fkl": 1.0}'
--per-position-loss-weight deep-exp-decay
--confidence-head-alpha 0.0
```

对应到例子：就是 **§2.1 + 固定（甚至深槽更重的）衰减**，位置 3 照样出梯度；`tv` / `nla` / `lk_hybrid` 已实现但没开；confidence head 的 overlap 信号没进总损失。

按改动从小到大，用这个例子可以怎么试：

1. 开 `lk_hybrid` 或 `tv`：位置 2 从「只拉 \(q(B)\)」变成「还要压掉多余的 \(q(A)\)」。
2. VAT / Spec-AUF：承认 \(k^\star=2\)，不要再拿 0.75 的权重刷位置 3。
3. REAL：若 serving 是 sampling，且不同分支的 \(\alpha_{k+1}\) 差得大，不要只用 overlap 连乘。
4. Draft-OPD / SpecOPD：若 CE/FKL 已降、ACL 仍平，问题在轨迹而不只在公式。

---

## 9. 本目录 PDF

| 文件 | 本节 |
|---|---|
| `2310.08461_DistillSpec.pdf` | 2.2 |
| `2408.15766_HASS.pdf` | 2.3 |
| `2403.00858_TVDpp-Direct-Alignment.pdf` | 3.3 |
| `2602.23881_LK-Losses.pdf` | 3.1–3.2 |
| `2608.30135_VAT.pdf` | 4.2 |
| `2607.01893_Spec-AUF.pdf` | 4.3 |
| `2610.23935_DScout.pdf` | 4.4 |
| `2609.24150_Acceptance-Aware-WTV.pdf` | 5.1–5.2 |
| `2611.14399_REAL-Loss.pdf` | 5.3 |
| `2602.05774_VSD.pdf` | 5.4 |
| `2608.05448_DBLast.pdf` | 5.5 |
| `2026.emnlp-main.1139_Draft-OPD.pdf` | 6.1 |
| `2611.02846_SpecOPD.pdf` | 6.2 |
| `2609.14717_Carryover-Drafting.pdf` | 6.3 |
