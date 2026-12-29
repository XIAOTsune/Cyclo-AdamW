# Cyclo-AdamW 2.2 · 算法定义与设计动机

[README](../README.md) · [PyTorch 实现](../src/cyclo_adamw.py) · [确定性驻点分析 / Stationarity](stationarity.md) · [核对指南与单元测试](verification_plan.md)

**问题：** AdamW 给出候选方向后，整个模型该走多快？每个参数张量是否都该走满这一步？Cyclo 将这两个问题分开，分别用损失反馈 $\phi_t$ 和张量门控 $q_{t,j}$ 回答。2.2 增加第三个问题：若上一步走得不如预期，能否改变下一步的方向？[介质响应](medium_response.md)是可选层，不传 `objective_id` 时沿用 2.1 的更新。

**In brief.** A common bounded multiplier controls the step budget. An optional one-sided contraction can change the Adam direction before gating. Each tensor can spend a fraction of that budget, determined by its current work, its own history and, optionally, alignment. The Adam moments and decoupled decay are not gated. Equations below use one-based update indices and real arithmetic.

## 1. 从摆线到反馈控制 / From cycloids to feedback

原始构思见 [FAN XIANGYANG 的提案](../README_ALGO.md)。最速降线问题中，从静止出发的质点速度取决于**已下降**的高度，$v^2=2g(h_0-h)$。这里选择按**剩余**损失的相对大小分配步长，目标是在接近低损失区域时减速。这是设计选择，不是从最速降线变分问题导出的解。损失不是到最优点的距离，$h_{DL}$ 也不是物理常数。

Let $t$ count calls with at least one nonempty gradient. For active global feedback, let $L_t\ge0$ be the finite, unscaled scalar loss **before** that update. For $0\le\alpha<1$:

$$
E_1=L_1,\qquad E_t=\alpha E_{t-1}+(1-\alpha)L_t\quad(t>1).
$$

令 $W$ 为 `warmup_steps`。在第一个满足 $t\ge\max(1,W)$ 且 $E_t>0$ 的时刻，锁定 $E_\star=E_t$，以后不重置。若尚未锁定、$t\le W$ 或 $\gamma=0$，取 $\phi_t=1$；否则

$$
\phi_t=\operatorname{clip}\left((E_t/E_\star)^\gamma,\phi_{\min},\phi_{\max}\right),
\qquad \eta_{t,j}=\ell_{t,j}\phi_t.
$$

- $\ell_{t,j}$ 是外部给定的基础学习率，$\eta_{t,j}$ 是门控前的学习率。`gamma=0` 时不维护损失 EMA；仅当开启介质观测时仍须传入有限损失，此时允许负值。
- `warmup_steps=0` 时门控从第一次更新开始。零参考不加人为常数：等到正的 EMA 出现；参考锁定后若 EMA 变成零，取下限。
- 参考值锁定后的非热身步，若未裁剪且 $E_t>0$，$\partial\log\phi_t/\partial\log E_t=\gamma$。所以 $\gamma$ 是反馈弹性，不是能量守恒系数。损失回升也可能放大步长；上限只能限制放大倍数，不能保证稳定。设置 `phi_bounds=(0.1, 1.0)` 可以禁止超过基础学习率。
- **Not a time schedule.** The reference is fixed, not a running maximum. The signal is invariant to positive rescaling but not to adding a constant. A nonzero loss floor can keep the multiplier above its lower clip. For objectives that can be negative, disable feedback or supply a meaningful nonnegative gap to a known lower bound.

## 2. 候选方向与实际更新 / Direction and update

对张量 $j$，$k$ 只数它自己有梯度的更新。省略张量下标，初值 $m_0=v_0=0$。使用当前梯度 $g$，逐元素计算：

$$
\begin{aligned}
m_k &= \beta_1m_{k-1}+(1-\beta_1)g, & \hat m_k &= m_k/(1-\beta_1^k),\\
v_k &= \beta_2v_{k-1}+(1-\beta_2)g^2, & \hat v_k &= v_k/(1-\beta_2^k),\\
d &= \hat m_k/(\sqrt{\hat v_k}+\varepsilon), & \theta^+ &= (1-\ell\lambda)\theta-\eta qz.
\end{aligned}
$$

默认 $z=d$。若调用者用相同 `objective_id` 认证相邻两次观测可比，则在热身后可依据上一步的预测落差与梯度差，沿一个方向收缩 Adam 提案，得到 $z$。参见[时序、投影与反例](medium_response.md)。完整顺序是：读取观测与反馈 → 更新矩并形成 $d$ → 得到 $z$ → 计算门控和更新 → 记录实际位移对应的预测量。最后的记录只在启用观测时发生。

$\varepsilon>0$ 放在偏差修正后的平方根之外。$q$ 为**每个张量一个标量**。无论 $q$ 多小，都照常更新两个矩；解耦权重衰减 $\lambda$ 使用基础学习率 $\ell$。即使 $q=0$，非零权重衰减仍可改变参数。相对于梯度项，衰减的权重会随 $\phi q$ 减小而上升。

**Missing is not zero.** A tensor with `grad is None` or zero elements skips its clock, decay, moments and gate history. An explicit zero gradient still advances the tensor clock. All groups share the same loss clock. During the first $W$ global updates, $q=\phi=1$: the update is ordinary AdamW, not a linear LR ramp. Without directional response, `gamma=0, gate="none"` keeps this reduction after warmup. A missing gradient on an otherwise active step invalidates the skipped tensor’s previous response gradient.

## 3. 张量要走满这一步吗？ / Work and gates

对有 $n$ 个元素的张量定义**单位学习率的作用量密度**及其带符号版本：

$$
A=\frac1n\sum_i |g_i z_i|,\qquad S=\frac1n\sum_i g_i z_i,\qquad |S|\le A.
$$

若 $g$ 是目标梯度，忽略权重衰减，$n\eta S$ 是候选步的一阶预测下降量，$n\eta A$ 是其绝对值的上界。取绝对值可以避免正负抵消，却也丢失了方向信息。二者都不是噪声估计器。求均值消除了重复相同坐标带来的总量变化，但改变张量分块仍会改变门控。

For `relative` and `aligned`, keep one scalar $R$ per tensor. Read the **previous** EMA first, then incorporate the current $A$, including during warmup. At the first observation $R_0=0$ is used for the decision, and $R_1=A_1$ for subsequent steps. For $k>1$ use $R_k=\rho R_{k-1}+(1-\rho)A_k$. Define $B_k=\max(A_k,\kappa R_{k-1})$, with $\kappa>0$ and $0\le\rho<1$.

| `gate` | $q$ after warmup | 含义 |
| --- | --- | --- |
| `none` | $1$ | 关闭门控；反馈与方向响应仍可独立启用 |
| `fixed` (default) | $\min(1,\eta A/h_{DL})$ | 延续 V2 的固定阈值；$h_{DL}=0$ 时关闭 |
| `relative` | $A/B$ | 当前工作量与自身历史比较，不把学习率变化算成信号变化 |
| `aligned` | $[S]_+/B$ | 在相对门控之上乘以方向一致性 $[S]_+/A$ |

$[x]_+=\max(x,0)$。相对模式中分母为零时取 $q=0$；无论哪种门控，$0\le q\le1$。`h_dl` 只影响 `fixed`；`kappa` 和 `action_beta` 只影响两种自适应模式。若门控超参数固定且长期 $A$ 为正且恒定，`relative` 趋向 $\min(1,1/\kappa)$，因此默认 $\kappa=1$ 不持续压缩恒定信号。

**手算例子。** 若 $g=(1,-1)$，$z=(4/3,2/3)$，历史项不超过当前 $A$，则 $A=B=1$，$S=1/3$。`relative` 放行全部，`aligned` 将**两个**坐标都乘 $1/3$，而非删除第二个坐标。如果把这两个坐标拆成两个张量，结果会不同。见 `test_alignment_uses_signed_sum_not_coordinate_mask`。

### 一个标量优化问题 / A scalar variational interpretation

令 $r=A$（相对）或 $r=S$（方向一致）。对 $B>0$，上述自适应门控恰为下列严格凹二次问题的唯一解：

$$
\max_{0\le u\le1}\left(ru-\frac{B}{2}u^2\right)
\quad\Longrightarrow\quad q=\operatorname{clip}(r/B,0,1).
$$

对 $u$ 求导得到 $r-Bu$，再把驻点投影到区间即可。$B=0$ 时目标恒为零，约定选最小的最优解。这里的 $B$ 是**自选惩罚系数**，不是 Hessian 的估计或上界。这个解释不意味着实际损失沿该步下降。

### 三个可检查的性质 / Checkable consequences

1. **步长耦合。** 当固定门控未饱和时，$\eta q=\eta^2 A/h_{DL}$。即保持当前 $g,z$ 不变，学习率减半会让梯度更新变成四分之一。自适应门控不直接使用 $\eta$，固定当前状态时只有一次缩放。沿不同轨迹，梯度当然也会改变。
2. **量纲。** 同时令 $L,g,\varepsilon$ 乘 $c>0$，从相同初值出发。归纳可得 $\hat m$ 乘 $c$，$\hat v$ 乘 $c^2$，$d,z,\phi$ 不变，$A,S,R,B$ 乘 $c$。所以 `relative` 和 `aligned` 的 $q$ 及参数轨迹在精确算术下不变。`fixed` 还需同步缩放 $h_{DL}$。仅缩放损失而不缩放 Adam 的 $\varepsilon$ 时，没有严格的轨迹不变性。
3. **局部方向。** 热身后 `aligned` 满足 $\langle g,-\eta qz\rangle=-n\eta [S]_+^2/B\le0$（零分母按零计）。这只控制梯度项的一阶变化。例：$f(x)=x^2/2$，从 $x=1$ 出发，第一步 $\varepsilon=1$、$\eta=6$、$q=1$、无衰减，得到 $x^+=-2$。虽然一阶预测方向正确，损失仍上升。小批次梯度也不必是总体目标的下降方向。

[进一步推导](stationarity.md)：固定阈值和自适应门控在一维二次函数上的不同渐近行为，以及全梯度、小步长、无权重衰减条件下的驻点界。**该分析不涵盖默认的随机训练配置。**

## 4. 与已有工作的关系 / Related work

- [Adam](https://arxiv.org/abs/1412.6980), [AdamW](https://arxiv.org/abs/1711.05101) and [PyTorch AdamW](https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html) supply the moment estimates, bias correction and decoupled decay baseline.
- [L4](https://arxiv.org/abs/1802.05074) and [Stochastic Polyak Step-size](https://proceedings.mlr.press/v130/loizou21a.html) also use objective information. Here a clipped EMA ratio modulates a base LR, rather than targeting a prescribed decrease or using a known optimal sample loss.
- [Cautious Optimizers, Algorithm 2 and Appendix A.5](https://arxiv.org/html/2411.16085v4) discuss both coordinate masks and scalar inner-product masks. The distinction here is a **continuous tensor-level fraction** normalized by absolute work and its history, not the idea of checking alignment itself.

这些是定位参考，并非穷尽性查新。项目没有声称首创损失自适应、方向掩码或 AdamW 的收敛理论。
