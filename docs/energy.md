# 钻头能先往上走一步吗？ / A discrete energy budget

[创作故事](origin_story.md) · [方向响应](medium_response.md) · [驻点证明](stationarity.md) · [精确分数与实现核对](../tests/test_energy.py)

**可以，而且不需要给它补充能量。** 下面有一个可以用纸笔算完的例子：钻头已经到达谷底，下一步却被惯性带了出去。损失升高，另一笔账降得更多。这个例子也说明，**允许上坡和知道何时值得上坡是两件事**。它这次恰好离开了最优点。

这里的“能量”是为离散更新构造的李雅普诺夫函数，不是机械能。条件很强：同一光滑目标的精确梯度、无权重衰减、足够小的步长等。结论不覆盖默认的随机训练，也不要求优化器在运行时知道损失下界或光滑常数。

## 1. 该把什么和损失记在一起？

沿用[驻点证明第 2 节](stationarity.md)的假设和时钟。目标 $f$ 有下界 $f_{\rm low}$，梯度是 $L$-Lipschitz，$L>0$。用精确算术，每次都对所有张量取梯度，初始矩为零，更新含偏差修正，`weight_decay=0`。取共同的一阶矩系数 $0<\beta=\beta_1<1$，$\beta_2\in[0,1)$，$\varepsilon>0$。

在位置 $\theta_t$，**先**读到 $g_t=\nabla f(\theta_t)$ 并更新一阶矩得到 $\hat m_t$，**再**记账，尚未移动：

$$
e_t=\hat m_t-g_t,\qquad C=\frac{1}{2\beta L},\qquad
\mathcal E_t=\underbrace{f(\theta_t)-f_{\rm low}}_{\text{loss gap}}+\underbrace{C\|e_t\|^2}_{\text{momentum lag}}.
$$

为什么记的是**滞后**，而不是动量的平方？假如一路上的坡度完全相同，偏差修正后的动量就等于眼前的梯度。它可以很大，却没有任何过时的信息。在下面的小步长条件下，只有旧坡度和当前坡度出现分歧，钻头才有可能被带上坡。第一步 $e_1=0$，所以初始预算恰好是目标差 $\Delta=f(\theta_1)-f_{\rm low}$，与计划训练几步无关。

## 2. 从一次更新推出逐步不等式

记 $s_t=\theta_t-\theta_{t+1}$，即实际位移的**反向**。对每个张量 $j$，$s_{t,j}=\eta_{t,j}q_{t,j}z_{t,j}$，其中 $\eta$ 已含损失反馈，$0\le\eta\le\eta_+$，$0\le q\le1$。允许热身、门控为零和可选转向。设

$$
J_t=\sum_j\eta_{t,j}q_{t,j}\|z_{t,j}\|^2,\qquad
K=\frac{L\beta}{1-\beta},\qquad
\delta=\varepsilon-\eta_+(K+L/2)>0.
$$

这一步只需要步长上界；后续[消去门值证明驻点界](stationarity.md)时还需要正下界。方向满足 $z=M\hat m$，其中 $0\prec M\preceq D^{-1}\preceq I/\varepsilon$，$D=\operatorname{diag}(\sqrt{\hat v}+\varepsilon)$。因此 $M\succeq\varepsilon M^2$，于是

$$
\langle\hat m_t,s_t\rangle\ge\varepsilon J_t,\qquad \|s_t\|^2\le\eta_+ J_t.
$$

光滑性给出两条关系。第一条来自偏差修正递推，第二条是对位移 $-s_t$ 的下降引理：

$$
\begin{aligned}
e_{t+1}&=\frac{\beta(1-\beta^t)}{1-\beta^{t+1}}(e_t+g_t-g_{t+1}),\\
\|e_{t+1}\|&\le\beta(\|e_t\|+L\|s_t\|),\\
f(\theta_{t+1})-f(\theta_t)&\le -\langle\hat m_t,s_t\rangle+\langle e_t,s_t\rangle+\tfrac L2\|s_t\|^2.
\end{aligned}
$$

现在能看出 $C$ 的用处。令 $u=\|e_t\|,\ v=\|s_t\|$，用 $uv$ 控制最坏情形的内积。把两笔账合并后，含滞后的三项可以恰好配成平方：

$$
uv+C\beta^2(u+Lv)^2-Cu^2
=Kv^2-\underbrace{\frac{1-\beta^2}{2\beta L}}_{A}(u-Kv)^2.
$$

代回，先保留真实方向的内积，再取统一上界：

$$
\begin{aligned}
\mathcal E_{t+1}-\mathcal E_t
&\le-\langle\hat m_t,s_t\rangle+(K+L/2)\|s_t\|^2-A(u-Kv)^2\\
&\le-\delta J_t-A(u-Kv)^2\le0.
\end{aligned}
$$

**若 $\beta=0$**，则 $e_t=0$。直接取 $\mathcal E_t=f(\theta_t)-f_{\rm low}$，由下降引理得 $\mathcal E_{t+1}-\mathcal E_t\le-(\varepsilon-\eta_+L/2)J_t$。不把零代进 $C,A$。

### 转向在这笔账里出现在哪里？

第一行保留了一个比统一步长条件更细的判据：只要 $\langle\hat m_t,s_t\rangle\ge(K+L/2)\|s_t\|^2$，这一步的总账就不会增加。此判据本身不需要 $\delta>0$。对[单侧修正](medium_response.md)，省略张量下标，令 $y$ 为梯度差、$b_j$ 为实际阻尼。由 $y^\top z=(1-b_j)y^\top d$ 得

$$
\langle\hat m,z\rangle=z^\top D z+
\frac{b_j}{1-b_j}\frac{(y^\top z)^2}{y^\top D^{-1}y}.
$$

无响应或 $y=0$ 时第二项定义为零。若 $z\ne0$，逐张量满足 $\eta q\le\langle\hat m,z\rangle/((K+L/2)\|z\|^2)$ 就足以满足该步判据。这里出现了实际分母和法向分量，而不只是 $\varepsilon$。但 $z$ 和 $q$ 也会随转向变化，不能据此说转向一定比直行节省能量。**代码没有额外裁剪步长。**

**怎样把单步判据接回驻点证明？** 保留原证明的其他条件（包括门控前的步长上下界），只把 $\delta>0$ 换成：存在与时间无关的 $\sigma>0$，每步都有

$$
\langle\hat m_t,s_t\rangle-(K+L/2)\|s_t\|^2\ge\sigma J_t.
$$

这样仍有 $\sum_t J_t\le\Delta/\sigma$、$f(\theta_t)\le f(\theta_1)$。原证明第二步的梯度界和第三步消去门值的论证不变。原步长条件蕴含这个条件（取 $\sigma=\delta$）；反过来，仅仅观察到几步满足判据，不能保证未来一直满足。

## 3. 上坡的预算有多大？

回到 $\delta>0$ 且 $0<\beta<1$。舍去非负项，得

$$
f(\theta_{t+1})-f(\theta_t)\le C\|e_t\|^2-\delta J_t.
$$

当眼前的坡度和动量一致时，这一步没有上坡的余地。有滞后时也未必会上坡。甚至可以给**所有上坡的总高度**一个有限上界：累加总账得 $\sum_t J_t\le\Delta/\delta$；对前面的滞后递推在任意有限前缀取序列二范数，用 $e_1=0$ 得 $\sum_t\|e_t\|^2\le K^2\sum_t\|s_t\|^2$。于是

$$
\sum_{t\ge1}[f(\theta_{t+1})-f(\theta_t)]_+
\le C K^2\eta_+\frac{\Delta}{\delta},\qquad [r]_+=\max(r,0).
$$

这限制的是累计回升量，不限制回升次数。它来自离散不等式，不是把上一步少降的那部分当作燃料。实际与预测的落差另见[沿路径的曲率积分](medium_response.md)。

## 4. 到了谷底，为什么还会再走？

令 $f(x)=x^2/2$，$x_1=1/2$，$f_{\rm low}=0$，$L=1$。取 $\beta_1=1/11,\ \beta_2=0,\ \eta=\varepsilon=1$。为隔离惯性，关闭反馈、热身、门控、权重衰减和方向响应。此时 $K=1/10,\ C=11/2,\ \delta=2/5$，满足上述条件。递推只剩

$$
m_t=\frac{m_{t-1}+10x_t}{11},\quad m_0=0,\qquad
\hat m_t=\frac{m_t}{1-11^{-t}},\qquad x_{t+1}=x_t-\frac{\hat m_t}{1+|x_t|}.
$$

| 观测 $t$ | $x_t$ | $\hat m_t$ | $e_t$ | 损失 | 总账 $\mathcal E_t$ |
| --- | --- | --- | --- | --- | --- |
| 1 | $1/2$ | $1/2$ | $0$ | $1/8$ | $1/8$ |
| 2 | $1/6$ | $7/36$ | $1/36$ | $1/72$ | $47/2592$ |
| 3 | $0$ | $1/57$ | $1/57$ | $0$ | $11/6498$ |
| 4 | $-1/57$ | $-599/41724$ | $7/2196$ | $1/6498$ | $730403/3481784352$ |

两次更新后，正好到了谷底。第三次读数时，梯度是零，动量却还指向原来的方向。于是下一步跨了过去。损失从零升到约 $0.000154$，总账却从约 $0.001693$ 降到 $0.000210$。如果改用在零梯度处会关上的门，轨迹就不同了。

这个例子在关闭转向时就成立，**不是新模块的性能证据**。要回答“该不该绕路”，仍须知道侧面的地形。这才引出[钻头的宽度](width.md)。
