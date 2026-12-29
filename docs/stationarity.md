# 门控会让优化器停在非驻点吗？ / Can a gate stall away from stationarity?

[算法定义 / Definitions](algorithm_design.md) · [实现 / Code](../src/cyclo_adamw.py) · [开放问题 / Open problems](dev_roadmap.md)

**结论先行。** 在下述全梯度、无权重衰减、步长充分小且有正下界的条件下，2.2 的四种门控在开启或关闭[介质响应](medium_response.md)时都满足 $\|\nabla f(\theta_t)\|\to0$。相对门控和方向一致门控允许某些步的门值为零，仍能给出与关闭门控相同阶的驻点上界。固定正阈值的界较弱；一维例子说明这种区别不只是证明技巧。

如果你关心“走到谷底后，为什么还能再上坡？”，可先看[离散能量与总回升预算](energy.md)。它在下面的前缀界之外给出了逐步不等式。

第 1、3 节隔离门控本身，关闭响应。第 2 节是包含响应的命题；证明由原来的逐坐标论证推广到逐张量的矩阵界。

**English summary.** We study the exact discrete update, not a continuous approximation. On a scalar quadratic, fixed positive thresholds give a polynomial tail, whereas historical normalization gives a geometric upper bound, even with an EMA. For general smooth lower-bounded objectives we bound momentum lag by actual displacement. The key to removing gate weights is that the **sum** of adaptive thresholds is controlled by the sum of observed work. No positive lower bound on the gates is assumed. The proof also covers bounded directional contractions in the Adam metric, not arbitrary rotations. These are sufficient conditions, not training recommendations or a speed comparison with AdamW.

## 1. 一个可以手算的例子 / A scalar separation

取 $f(x)=x^2/2$，$x_1>0$，$\beta_1=\beta_2=0$，无权重衰减、热身或损失反馈。令步长恒为 $0<\eta<\varepsilon$。在这个例子里

$$
d_t=\frac{x_t}{x_t+\varepsilon},\quad A_t=S_t=\frac{x_t^2}{x_t+\varepsilon},\quad
x_{t+1}=x_t\left(1-\frac{\eta q_t}{x_t+\varepsilon}\right).
$$

因为 $0\le q_t\le1$，所以 $0<x_{t+1}\le x_t$。以下结论使用精确算术。

### 固定阈值 / Fixed threshold

设 $h=h_{DL}>0$。若 $x_t$ 的极限为正，$q_t=\min(1,\eta A_t/h)$ 和 $d_t$ 的极限也为正，与迭代收敛矛盾。因此 $x_t\to0$，最终门控始终未饱和：

$$
x_{t+1}=x_t-\frac{\eta^2 x_t^3}{h(x_t+\varepsilon)^2}.
$$

由此 $x_{t+1}/x_t\to1$。对倒数平方作差，分解分子为 $(x_t-x_{t+1})(x_t+x_{t+1})$，再对差分取算术平均，得到

$$
\frac{1}{x_{t+1}^2}-\frac{1}{x_t^2}\longrightarrow\frac{2\eta^2}{h\varepsilon^2},
\qquad x_t\sim\frac{\varepsilon\sqrt h}{\eta\sqrt{2t}}.
$$

因而 $f(x_t)=\Theta(1/t)$，且 $\sum_t |f'(x_t)|^2=\infty$。这不代表所有问题都具有这个速率。

### 相对门控与方向一致门控 / Relative and aligned gates

二者在这里完全相同。任取 $0\le\rho<1$ 和 $\kappa>0$。第一步 $q_1=1$，$R_1=A_1$。从第二步起，令

$$
b=\frac{1}{\max(1,2\kappa)},\qquad c=\frac{\eta b}{2(1-\rho)},\qquad V_t=x_t^2+cR_{t-1}.
$$

展开平方，利用 $\eta q_t/(x_t+\varepsilon)<1$ 及 EMA 递推，得到

$$
V_{t+1}-V_t\le -\eta q_t A_t+\frac{\eta b}{2}(A_t-R_{t-1}).
$$

- 若 $R_{t-1}\le2A_t$，则 $q_t\ge b$，右侧至多为 $-\eta b(A_t+R_{t-1})/2$。
- 若 $R_{t-1}>2A_t$，则 $R_{t-1}-A_t\ge(A_t+R_{t-1})/3$，仅历史项的回落就让右侧至多为 $-\eta b(A_t+R_{t-1})/6$。

又 $V_t\le M(A_t+R_{t-1})$，其中 $M=\max(x_1+\varepsilon,c)$，故

$$
x_t^2\le V_t\le \left(1-\frac{\eta b}{6M}\right)^{t-2}V_2,\qquad t\ge2.
$$

这是一个**几何上界**，不是最优常数。关闭门控也有几何上界。这里区分的是两类阈值在接近零时的行为，并未证明加入门控优于不加门控。

## 2. 确定性驻点界 / Deterministic stationarity bound

### 假设与命题 / Assumptions and claim

1. $f:\mathbb R^d\to\mathbb R$ 有下界 $f_{\rm low}$，梯度全局 $L$-Lipschitz，$L>0$。不要求凸。每步、每个张量都使用同一目标的精确梯度 $g_t=\nabla f(\theta_t)$。
2. 固定有限个非空张量，初始矩为零，按 [算法定义](algorithm_design.md) 做偏差修正。`weight_decay=0`。取共同的 $\varepsilon>0$、$\beta_1,\beta_2\in[0,1)$，各张量的门控模式和超参数固定。允许有限热身，允许不同张量选不同门控。
3. 每一步、每个张量都用 $z=M\hat m$ 计算门控和更新。对 $D=\operatorname{diag}(\sqrt{\hat v}+\varepsilon)$，要求存在统一的 $0\le a<1$，使对称矩阵 $M$ 满足 $(1-a)D^{-1}\preceq M\preceq D^{-1}$。关闭响应时 $M=D^{-1}$；开启时取 $a$ 为 `response_strength`，见[单侧投影推导](medium_response.md)。不要求 $M$ 独立于当前梯度。
4. **门控前**的步长（含损失反馈）满足 $0<\eta_-\le\eta_{t,j}\le\eta_+$。要求

$$
K=\frac{L\beta_1}{1-\beta_1},\qquad \delta=\varepsilon-\eta_+(K+L/2)>0.
$$

在精确算术下，有下列与迭代步数 $T$ 无关的可和性及由此得到的界：

| 张量门控 / Modes | 可和性 / Summability | $\min_{1\le t\le T}\lVert g_t\rVert^2$ |
| --- | --- | --- |
| 仅 `none`、`relative`、`aligned` 或 `fixed` 且阈值为零 | $\sum_t\lVert g_t\rVert^2<\infty$ | $O(1/T)$ |
| 允许任意张量使用固定正阈值 | $\sum_t\lVert g_t\rVert^4<\infty$ | $O(1/\sqrt T)$ |

两行均推出**整个序列**的梯度趋于零，不推出参数序列收敛、达到局部最小点或每步损失下降。第二行是上界，不是匹配的最坏情形下界。

### 第一步：用实际位移控制动量滞后 / Bound the momentum lag

写 $s_t=\theta_t-\theta_{t+1}$，于是 $s_{t,j}=\eta_{t,j}q_{t,j}z_{t,j}$。令 $e_t=\hat m_t-g_t$。偏差修正给出 $e_1=0$，且对 $t\ge2$，

$$
e_t=a_t(e_{t-1}+g_{t-1}-g_t),\qquad a_t=\frac{\beta_1(1-\beta_1^{t-1})}{1-\beta_1^t}\le\beta_1.
$$

对任意序列记 $\|v\|_{2,T}^2=\sum_{t=1}^T\|v_t\|^2$，向量范数为欧氏范数。用三角不等式及光滑性，

$$
\|e\|_{2,T}\le\beta_1\big(\|e\|_{2,T}+L\|s\|_{2,T}\big)
\quad\Rightarrow\quad \|e\|_{2,T}\le K\|s\|_{2,T}.
$$

即使某一步 $q=0$，动量仍然吸收新梯度，这个递推才成立。

### 第二步：先控制带门值的方向 / Weighted energy

定义 $D_T=\sum_{t\le T,j}\eta_{t,j}q_{t,j}\|z_{t,j}\|^2$。则 $\|s\|_{2,T}^2\le\eta_+D_T$。由于 $0\prec M\preceq D^{-1}\preceq I/\varepsilon$，它的每个特征值 $\mu$ 都满足 $\mu\ge\varepsilon\mu^2$。于是每个张量有

$$
\langle\hat m,z\rangle=\hat m^\top M\hat m\ge\varepsilon\hat m^\top M^2\hat m=\varepsilon\|z\|^2.
$$

用光滑性对位移 $-s_t$ 展开并求和：

$$
\begin{aligned}
f(\theta_{T+1}) &\le f(\theta_1)-\varepsilon D_T+\sum_{t\le T}\langle e_t,s_t\rangle+\tfrac L2\|s\|_{2,T}^2\\
&\le f(\theta_1)-\delta D_T.
\end{aligned}
$$

令 $\Delta=f(\theta_1)-f_{\rm low}$。对每个前缀都有 $D_T\le\Delta/\delta$，故 $\sum_{t,j}q_{t,j}\|z_{t,j}\|^2$ 和 $\sum_t\|e_t\|^2$ 均有限。又 $f(\theta_t)\le f(\theta_1)$，将光滑性不等式应用于虚拟点 $\theta_t-g_t/L$ 可得

$$
\|g_t\|\le G=\sqrt{2L\Delta}.
$$

偏差修正后的二阶矩是历史梯度平方的凸组合，故每个坐标的分母在 $[\varepsilon,G+\varepsilon]$ 内。此时再使用假设 3 的下界，得到

$$
H=\frac{G+\varepsilon}{1-a},\qquad I/H\preceq M\preceq I/\varepsilon.
$$

这里不需要额外假设全空间梯度有界。与不修正的情形相比，$H$ 变大，但步长的充分条件未变。

### 第三步：把带权界还原为驻点界 / Remove the gate weights

固定一个有 $n$ 个元素的张量，省略 $j$。记 $u_t=\|g_{t,j}\|^2$，$w_t=\|e_{t,j}\|^2$，$P_t=[S_t]_+$。由 $g=M^{-1}z-e$ 和 $\|M^{-1}\|_2\le H$ 有 $u_t\le2H^2\|z_{t,j}\|^2+2w_t$，从而 $\sum_t q_t u_t<\infty$。注意修正后 $M$ 不一定对角。由 $nA_t\le\|g\|\|z\|$、$nS_t=g^\top M(g+e)$、上述矩阵界及 Young 不等式，

$$
\begin{aligned}
n A_t &\le (u_t+\sqrt{u_t w_t})/\varepsilon\le (3u_t+w_t)/(2\varepsilon),\\
n P_t &\ge n S_t\ge u_t/H-\sqrt{u_t w_t}/\varepsilon
\ge u_t/(2H)-Hw_t/(2\varepsilon^2).
\end{aligned}
$$

因此 $Q=\sum_t q_t A_t<\infty$，并且 $u_t\le 2HnP_t+(H/\varepsilon)^2w_t$。对 `none` 或零阈值，$q=1$，已证 $\sum_t u_t<\infty$。其余模式统一写出分母：

- `fixed`：$B_t=\max(A_t,h_{DL}/\eta_t)$；
- `relative`、`aligned`：$B_t=\max(A_t,\kappa R_{t-1})$。

对这三种门控，**包括热身和零分母情形**，均有 $P_t\le A_t$ 且 $P_t\le q_tB_t$，于是

$$
P_t^2\le q_t A_t B_t. \tag{1}
$$

**固定正阈值。** 因为 $u_t\le G^2$、$\sum_t w_t<\infty$、$\eta_t\ge\eta_->0$，所以 $B_t$ 一致有界。由 (1) 得 $\sum_t P_t^2\le Q\sup_t B_t<\infty$，再用 $\sum_t w_t^2<\infty$ 得 $\sum_t u_t^2<\infty$。

**两种自适应门控。** 此时还有更强的约束。展开 EMA 的几何级数，注意 $R_1=A_1$ 的特殊初始化，则

$$
\sum_{t=1}^T B_t\le \sum_{t=1}^T(A_t+\kappa R_{t-1})
\le \left(1+\frac{\kappa}{1-\rho}\right)\sum_{t=1}^T A_t.
$$

令 $U_T=\sum_{t=1}^T u_t$，$W_e=\sum_t w_t<\infty$。由 (1) 与 Cauchy–Schwarz 不等式，

$$
\sum_{t=1}^T P_t\le\sqrt{Q\sum_{t=1}^T B_t}
\le \sqrt{\frac{Q(1+\kappa/(1-\rho))}{2n\varepsilon}(3U_T+W_e)}.
$$

代回 $u_t$ 的上界后，$U_T\le C_0+C_1\sqrt{U_T}$，其中 $C_0,C_1$ 为与 $T$ 无关的非负常数。解关于 $\sqrt{U_T}$ 的二次不等式即得 $\sup_T U_T<\infty$。这一步不需要假设门值远离零。

最后对有限个张量求和。若某些张量只有四次可和性，使用 $(\sum_{j=1}^J u_{t,j})^2\le J\sum_{j=1}^J u_{t,j}^2$。取前 $T$ 步的最小值不大于平均值，就得到表中两个界。证毕。

### 为什么不能任意增大步长？ / An exact two-cycle

当 $\beta_1=0$ 时，上面的充分条件是 $\eta_+<2\varepsilon/L$。对 `none` 和默认 $\kappa=1$ 的两种自适应门控，**任何严格大于这个界的恒定步长都存在反例**，即使损失反馈开启也一样。

取 $f(x)=Lx^2/2$，无衰减，$\beta_1=0$，任意 $0\le\beta_2<1$，使用目标值本身作为损失信号。令基础学习率 $\ell>2\varepsilon/L$，从 $x_1=r=\ell/2-\varepsilon/L>0$ 出发。若截至第 $t$ 步都满足 $|x_k|=r$，则损失恒定，故 $\phi_t=1$；偏差修正后 $\hat v_t=L^2r^2$，因此

$$
d_t=\frac{Lx_t}{Lr+\varepsilon}=\frac{2x_t}{\ell},\qquad A_t=S_t=\frac{2Lr^2}{\ell}.
$$

作用量恒定且方向一致，`relative` 和 `aligned` 在 $0<\kappa\le1$ 时始终取 $q_t=1$，不受热身或 EMA 系数影响。`none` 同样如此，`fixed` 在 $0<h_{DL}\le2Lr^2$ 时也会放行全步。于是 $x_{t+1}=x_t-\ell d_t=-x_t$，归纳得 $x_t=(-1)^{t-1}r$。参数在两点间跳动，梯度范数恒为 $Lr>0$。

**转向也没有打破这个周期。** 首步无历史。第二步起，若前一步从 $-x_t$ 来，则 $y_t=2Lx_t$，$y_t(-d_t)=-4Lx_t^2/\ell<0$。即使实测下降为零、全局阻尼达到上限，也已反向离开，故 $z_t=d_t$，上面的归纳对开启响应仍成立。对应 `test_response_does_not_break_overshoot_cycle`（[测试](../tests/test_response.py)）。

这里没有判断等号情形，也没有证明非零动量时的界最优。关于 Adam 本身的周期现象可参阅 [Bock & Weiß](https://arxiv.org/abs/2210.02070)；上面直接核对了本项目的偏差修正、反馈和门控。对应的 [单元测试](../tests/test_optimizer.py) 是 `test_two_cycle`。

## 3. 一个随机反例 / Unbiased gradients need not give unbiased gated steps

为什么不把第二节直接推广到小批次？下面用三个离散取值隔离门控本身的影响。设样本损失为 $f_a(x)=(x+a)^2/2$，每一步独立抽取 $a$，分别以 $6/19,9/19,4/19$ 的概率取 $1,-2,3$。因为 $\mathbb E[a]=0$，总体目标的最优点是 $x=0$。

取 $\beta_1=\beta_2=0,\varepsilon=1,\eta=3/2,\kappa=1$，`warmup_steps=1, gamma=0, weight_decay=0`。从 $x_1=1$ 出发，**条件于第一步抽到 $a=1$**，则 $g_1=2,d_1=2/3$，得到 $x_2=0,R_1=4/3$。在这个可达的历史下，第二步 `relative` 和 `aligned` 完全一致：

| $a$ | 概率 | $g_2$ | $d_2$ | $A_2=S_2$ | $q_2$ |
| --- | --- | --- | --- | --- | --- |
| $1$ | $6/19$ | $1$ | $1/2$ | $1/2$ | $3/8$ |
| $-2$ | $9/19$ | $-2$ | $-2/3$ | $4/3$ | $1$ |
| $3$ | $4/19$ | $3$ | $3/4$ | $9/4$ | $1$ |

对第二步取条件期望，$\mathbb E[g_2]=\mathbb E[d_2]=0$，但

$$
\mathbb E[q_2d_2]=\frac{3\cdot(3/8)-6+3}{19}=-\frac{15}{152}.
$$

也就是说，未门控的 Adam 方向此时恰好均值为零，而加入门控后产生了非零的条件平均位移。**逐样本方向一致不等于总体方向无偏。** 这是一个单步反例，不是随机迭代发散的证明。可直接核对 [三种结果的穷举单元测试](../tests/test_optimizer.py)；不需要随机抽样。

## 4. 这份推导不说明什么 / Scope

- 步长条件很保守。例如 $L=1,\beta_1=0.9,\varepsilon=10^{-8}$ 时要求 $\eta_+<10^{-8}/9.5$。**默认学习率不满足这个例子的充分条件**，不满足条件也不等于发散。
- 证明只用到 $\eta$ 的上下界，并未证明平方根反馈优于其他反馈或固定步长。退火到零的步长不能直接套用本证明。
- 小批次噪声、梯度裁剪、缺失梯度、浮点误差和非零解耦权重衰减都可能改变关键等式。例如有衰减时 $s$ 还包含 $\ell\lambda\theta$，不再等于 $\eta qz$。
- This is a derivation for the stated model, open to independent checking. It does not certify the defaults, stochastic convergence, generalization or wall-clock performance.
