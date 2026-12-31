# 损失改变惯性，还是改变时钟？

[论文工作稿](../paper/manuscript.md) · [折射主账本](hamiltonian_refraction.md) · [数值核对](../tests/test_hamiltonian_clock.py) · [2.2 算法定义](algorithm_design.md) · [历史数据的边界](verification_plan.md) · [不预设平方根：一步的进展与灵敏度](hamiltonian_response.md)

**研究问题。** 上一轮在特定机械能下发现单边反馈可能增能。这个反例能否证明优化器必须给梯度乘一个折射因子？不能。下面不改那一步更新，先从它反推另一套能量，再比较两种动力学各自能保证什么。这里的 $U_t=f(\theta_t)$ 是同一确定性目标的即时读数，不是损失 EMA；不含偏差修正与权重衰减。两种模型都不是 `src/cyclo_adamw.py` 2.2.0。

## 1. 从同一条速度方程反推两种模型

记 $\delta=1-\beta>0$，$0\le\beta<1$，$\alpha=\eta/\delta$，$\eta>0$，$W=D^{-1}$。暂时固定 $D\succ0$，使用正梯度动量。取主账本的相对论动能 $\Phi(m)=\kappa^2(\sqrt{1+\|m\|_W^2/\kappa^2}-1)$，$q(m)=(1+\|m\|_W^2/\kappa^2)^{-1/2}$，$\nabla\Phi(m)=q(m)Wm$；也可取牛顿动能 $\|m\|_W^2/2$，此时 $q=1$。令 $g=\nabla f(\theta)$。希望保留的速度方程为

$$
\dot\theta=-\eta\phi(U)\nabla\Phi(m).
$$

**A. 改变动能。** 取 $H=U+\alpha\phi(U)\Phi(m)$，用 $\dot\theta=-\delta\nabla_m H$、$\dot m=\delta\nabla_\theta H-\delta m$，必有 $\dot m=\delta[(1+\alpha\phi'(U)\Phi(m))g-m]$。在这套能量和固定的正则耦合下，折射力不能随意删去。

**B. 保留原始梯度的指数平均。** 要求 $\dot m=\delta(g-m)$。在可分离能量 $B=F(U)+\alpha\Phi(m)$ 中，把保守部分的时间倍率记为 $a(U)>0$：

$$
\dot\theta=-\delta a(U)\nabla_m B,\qquad
\dot m=\delta a(U)\nabla_\theta B-\delta m.
$$

逐项匹配速度和力的系数，得到 $a=\phi$、$a F'=1$。固定 $F(0)=0$ 后，势能在这个假设族内已被确定：

$$
\boxed{B=\int_0^U\frac{du}{\phi(u)}+\alpha\Phi(m)},\qquad
\dot B=-\eta\langle m,\nabla\Phi(m)\rangle\le0.
$$

用局部时间 $d\tau=\phi(U)\,dt$ 看，模型 B 的保守部分恢复常系数正则耦合，阻尼率变为 $\delta/\phi(U)$。**这不是把模型 A 的同一条轨迹快放或慢放**：势能和阻尼也变了。对 B 先更新动量、再以步首 $\phi_t$ 和新动量移动，得到显式迭代

$$
m_t=\beta m_{t-1}+\delta g_t,\qquad
\theta_{t+1}=\theta_t-\eta\phi_t\nabla\Phi_{D_t}(m_t).
$$

**同一步的两笔账。** 复用[主账本第 2 节](hamiltonian_refraction.md)的牛顿爬坡状态：$f(x)=x^2/2$，$D=1$，$x=-0.04$，$m_{\rm old}=1.5$，$\beta=0.999$，$\eta=0.002$，$\phi(U)=\sqrt{(U+0.0005)/0.5}$。只算一次 $s=1$ 的更新，得到

$$
\Delta U=+6.12422\times10^{-6},\qquad
\Delta H=+4.00370\times10^{-5},\qquad
\Delta B=-4.49766\times10^{-3}.
$$

这里 $H$ 和 $B$ 都用更新前后的对应状态计算。比较的是符号，不是不同能量的降幅。这是给定的单步状态，不断言它能从零动量出发到达。

## 2. 为什么平方根值得留下？

> 此处先给定平方根，再看它的性质。[从单步优化目标出发的另一条推导](hamiltonian_response.md)不指定函数形状；其结论依赖灵敏度的计价方式和维数。

令 $\phi(U)=\sqrt{(U+U_0)/E_\star}$，$U_0,E_\star>0$，$\kappa^2=\kappa_0^2 E_\star/\eta$。用同一个函数 $h(z)=\sqrt{1+z}-1$ 写 B：

$$
B=2\sqrt{E_\star U_0}\, h(U/U_0)+\alpha\kappa^2 h(\|m\|_W^2/\kappa^2).
$$

这给平方根一个可检查的解释。若 $f\ge0$ 且梯度 $L$-Lipschitz，下降引理在 $\theta-g/L$ 给出 $\|g\|_2^2\le2LU$。因此在局部时间下，势能斜率和动能斜率都受限：

$$
\|\nabla_\theta F(f)\|_2=\frac{\|g\|_2}{\phi(U)}\le\sqrt{2LE_\star},\qquad
\|\nabla_m\Phi(m)\|_D<\kappa.
$$

在 $f(x)=x^2/2$ 上，幂律族的 $|dF(f(x))/dx|\sim(2E_\star)^\gamma |x|^{1-2\gamma}$。只有 $\gamma=1/2$ 令远处的力趋向有限非零幅值。**这是选择一种大残差响应的理由，不是最短到达时间的定理。** 在实际迭代里，$\phi F'=1$，注入动量的仍是原始梯度，并未裁剪它。

把两个根号合并，B 的实际位移是

$$
\boxed{\Delta\theta_t=-\eta\sqrt{\frac{U_t+U_0}{E_\star+\eta\|m_t\|_{W_t}^2/\kappa_0^2}}\,W_t m_t},\qquad
\|\Delta\theta_t\|_{D_t}^2<\eta\kappa_0^2(U_t+U_0).
$$

位移上界也适用于模型 A，但两者的 $m_t$ 不同。B 不需要隐式求根。固定 $\eta,\beta,\kappa_0$，将 $(f,g,D_t,U_0,E_\star,m)\mapsto c(f,g,D_t,U_0,E_\star,m)$，$c>0$，则 $\kappa^2$ 和 $\|m\|_{W_t}^2$ 都乘 $c$，$B$ 乘 $c$，位移不变。若固定 $D$ 的数值而只缩放损失，则无此结论。

**零点检验。** 若按 $E_\star=U_1+U_0$ 定标，换成 $f+b$ 并重设参考值，但保持 $U_0$ 不变，则极小点的倍率从 $\sqrt{(f_*+U_0)/(U_1+U_0)}$ 变为 $\sqrt{(f_*+b+U_0)/(U_1+b+U_0)}$。当 $b\to+\infty$，它趋于 1；对固定状态，$q\to1$，A 的折射修正也趋于零。梯度和 Hessian 都没变。用绝对损失控制快慢，必须解释损失零点为什么有意义。

## 3. 单边反馈也有离散耗散界

设 $f\ge0$、$L$-光滑，$\phi$ 在 $[0,\infty)$ 连续、正且非减。$F'=1/\phi$ 非增，所以 $F$ 凹，**不要求 $\phi$ 本身凹**。取 $D_t\succeq\varepsilon I$，$r_t=\|m_t\|_{W_t}^2$，$v_t=\nabla\Phi_{D_t}(m_t)$，记

$$
B_t=F(U_t)+\alpha\Phi_{D_t}(m_{t-1}),\qquad
J_t=\alpha[\Phi_{D_{t+1}}(m_t)-\Phi_{D_t}(m_t)].
$$

由切线界、下降引理和 $\|v_t\|_2^2\le q_t^2r_t/\varepsilon$，

$$
F(U_{t+1})-F(U_t)\le\frac{U_{t+1}-U_t}{\phi_t}
\le-\alpha\langle m_t-\beta m_{t-1},v_t\rangle+\frac{L\eta^2\phi_t}{2\varepsilon}q_t^2r_t.
$$

以下暂略 $D_t$ 下标。将内积拆为 $\beta\langle m_t-m_{t-1},v_t\rangle+\delta\langle m_t,v_t\rangle$。第一项用凸性，第二项用 $\langle m_t,v_t\rangle=\Phi(m_t)+q_t^2r_t/(1+q_t)$，得

$$
\langle m_t-\beta m_{t-1},v_t\rangle\ge
\Phi(m_t)-\Phi(m_{t-1})+\delta\left(\Phi(m_{t-1})+\frac{q_t^2 r_t}{1+q_t}\right).
$$

加上动能差，得到

$$
\boxed{B_{t+1}-B_t\le-\eta\Phi_{D_t}(m_{t-1})
-\eta\left(\frac{1}{1+q_t}-\frac{L\eta\phi_t}{2\varepsilon}\right)q_t^2r_t+J_t.}
$$

取 $m_0=0$，$\varepsilon I\preceq D_t\preceq D_{t+1}\preceq M I$，$0<\eta\le\varepsilon/(L\phi(U_1))$。若 $B_t\le B_1=F(U_1)$，由 $F$ 严格递增得 $U_t\le U_1$，故括号非负，且 $J_t\le0$。归纳得单调性。对任意有限前缀累加，得到 $\sum_{t=1}^T\Phi_{D_t}(m_{t-1})\le B_1/\eta$。即使步长取等号，第一项也足够：令 $P_t=\Phi_{D_t}(m_{t-1})$，则

$$
\|m_{t-1}\|_2^2\le M(2P_t+P_t^2/\kappa^2)\le M(2+B_1/(\eta\kappa^2))P_t.
$$

牛顿情形去掉 $1/\kappa^2$ 项。由 $g_t=(m_t-\beta m_{t-1})/\delta$ 即得 $\sum_{t\ge1}\|g_t\|_2^2<\infty$。若分母回落，$J_t$ 可能为正；若反馈取 EMA，$1/\phi_t$ 未必是 $F'(U_t)$。不把结论移植到普通 AdamW 或随机训练。

## 4. 多出来的折射力能做什么？

**从相同状态走一步。** 冻结 $D$，固定相同的 $\theta,m_{\rm old},\Phi,\eta,\beta$。记 $m_B=\beta m_{\rm old}+\delta g$，$m_A=m_B+\delta(s-1)g$，其中 A 使用主账本的半隐式根 $s=1+\alpha\phi'(U)\Phi(m_A)$。假设根存在且 $\phi'\ge0$。定义原目标的一阶预测下降 $P_i=-g^\top\Delta\theta_i$。若 $s>1$，

$$
P_A-P_B=\frac{\eta\phi}{\delta(s-1)}\langle m_A-m_B,\nabla\Phi(m_A)-\nabla\Phi(m_B)\rangle\ge0
$$

来自凸梯度的单调性。$s=1$ 时位移相同。**预测下降可以仍为负**；这个比较既不控制实际损失的二阶余项，也不能把两条已分开的轨迹再当作相同状态。

**在驻点附近。** 对固定 $D$、$f$ 在驻点 $\theta_*$ 附近二阶连续可微、$\phi>0$ 光滑，以固定正尺度 $r_\theta,r_m$ 分别归一化参数和动量，令 $e=\|\theta-\theta_*\|/r_\theta+\|m_{\rm old}\|/r_m$。则 $g=O(e)$，$U-U_*=O(e^2)$。A 的隐式方程在 $(\theta_*,0,s=1)$ 对 $s$ 的残差导数为 1，故局部根连续且 $m_A=O(e)$。两种模型中 $q-1=O(e^2)$，A 中 $s-1=O(e^2)$。所以相对于同状态、常倍率 $\phi_* = \phi(U_*)$ 的普通预条件动量，两个更新映射的差都是 $O(e^3)$。它们的一阶线性化相同；这不是非线性阶段的速度比较。

**从相同初值走多步。** 取 $f(x)=x^2/2$，$x_1=1$，$m_0=0$，$D=L=\varepsilon=1$，$\beta=0.9$，$\eta=0.08$，$U_0=1/8$，$E_\star=5/8$，$\gamma=1/2$，$\kappa_0=1$。下表关闭反馈即 $\phi\equiv1$，关闭限速即牛顿动能，除 A 外均 $s=1$。所有分支满足各自的耗散充分条件：B 有 $\eta\le1$；A 的主账本压缩上界左端为 $0.4\le1/2$，步长满足 $0.08\le1/12$。

以**已完成更新数** $n$ 计，$u_n=f(x_{n+1})$。目标 $a=10^{-4}$，首次进入指 $\min\{n:u_n\le a\}$，稳定进入指 $\min\{n:\forall k\ge n,\ u_k\le a\}$。最后一列是总账首次低于势能阈值的步数，B 用 $B_{n+1}< F(a)$，A 用 $H_{n+1}< a$。能量单调、动能非负，故此后不可能再出界。

| 同一固定度规下的更新 | 首次进入 | 稳定进入 | 能量确认不再出界 |
| --- | ---: | ---: | ---: |
| 普通动量 | 28 | 66 | 78 |
| 仅限速 $q$ | 29 | 66 | 78 |
| 仅反馈 $\phi$ | 58 | 58 | 69 |
| B：反馈与限速 $\phi,q$ | 59 | 59 | 70 |
| A：反馈、限速与折射 $\phi,q,s$ | 49 | 79 | 82 |

[核对脚本](../tests/test_hamiltonian_clock.py)用 80 位工作精度的区间算术逐步比较前 100 步与两个阈值，要求区间不跨阈值。A 以 $z=1/q-1$ 求解：令 $p=\beta m_{\rm old}+\delta x$，$d=\eta\kappa^2\phi'(U)x$，则 $m=p+dz$；代入 $\kappa^2(z^2+2z)=m^2$，取非负根并复核未平方关系。第 100 步以后的判断来自上述能量界，不是把有限窗口当作无限时间。复核命令（环境需含 `pytest`、`torch`、`mpmath`）：`python -m pytest -q tests/test_hamiltonian_clock.py`。

与 B 相比，A 提前 10 步首次进入，却晚 20 步稳定进入；只保留反馈这一行反而最早稳定进入。这是挑选来区分两种指标的解析目标，**不是**普遍排序、独立调参的性能对照或神经网络实验。下一步应先规定想优化的指标，再让更复杂的公式与仅反馈、充分调参的普通动量及 AdamW 在匹配预算下竞争。

## 5. 拿掉物理术语，算法还剩什么？

在上述单个全局标量、无偏差修正和衰减的模型中，B 恰为普通预条件动量加一个随状态变化的学习率 $\eta\phi_t q_t$。A 多做了什么？定义无量纲的 $w_0=1$，$w_t=\beta w_{t-1}+\delta s_t$，$n_t=m_t/w_t$。直接除以 $w_t$ 得到

$$
\boxed{\begin{aligned}
\tilde\beta_t&=\beta w_{t-1}/w_t,\qquad \tilde\eta_t=\eta w_t\phi_t q_t,\\
n_t&=\tilde\beta_t n_{t-1}+(1-\tilde\beta_t)g_t,\qquad
\Delta\theta_t=-\tilde\eta_t W_t n_t.
\end{aligned}}
$$

因为 $1-\tilde\beta_t=\delta s_t/w_t>0$，新系数仍在 $[0,1)$。当 $\beta>0$ 时，$s_t>w_{t-1}$ 才使当步的旧动量权重低于 $\beta$；仅有 $s_t>1$ 不够。B 中 $w_t\equiv1$。因此 A 联动改变了**步幅和梯度平均的记忆长度**。这是等价改写，不是绕过求根的新算法，也不直接描述 2.2 的逐张量门控。

这给出一个可证伪的对照：在同一初值与梯度序列生成条件下回放两条标量序列，理应重现原轨迹，只能用作实现核对。要检验在线反馈是否提供了有用的信息，应在独立训练上记录日程，再到未参与记录的种子和数据顺序上配对比较实时控制、固定回放、仅实时步幅与调好参的基线。预先约定验证指标、持续达标窗口及计算预算；随机训练不沿用第 4 节的无限尾部保证。

## 6. 限速是在什么时候帮忙？

**先找已有的基线。** 取 $D=I$、$\phi\equiv1$、$0<\beta<1$，此时 $s=1$。在无量纲坐标下，令 $p=-m/\delta$，$M=1/(\eta\delta)$，$c=\eta\kappa$，A、B 都变成

$$
p^+=\beta p-g,\qquad \theta^+=\theta+\frac{p^+}{M\sqrt{1+\|p^+\|^2/(Mc)^2}}.
$$

这正是 França、Sulam、Robinson、Vidal（NeurIPS 2020，*Conformal Symplectic and Relativistic Optimization*，式 23）的一阶相对论动量离散化，取其步长为 1、阻尼系数为 $-\log\beta$。不把这一特例当作新算法，也不把该文的其他离散化或实验结论移到这里。需要检验的是损失与速度的联动有没有增益。

**固定这一步的候选动量。** 令 $d=\eta\phi Wm$，不限速走 $-d$，限速走 $-qd$。在 Hessian 为 $H_f$ 的二次函数上，记 $P=g^\top d$、$C=d^\top H_f d$，两者都有损失的量纲。直接展开得

$$
f(\theta-qd)-f(\theta-d)=(1-q)\left(P-\frac{1+q}{2}C\right).
$$

当 $0<q<1$ 时，只有 $P<(1+q)C/2$，限速才使这一步的终点更低。$q$ 只看动量的模，既不知道它与坡度的夹角，也不知道沿途的曲率。特别地，B 从零动量出发，若 $g_1\ne0$ 且满足第 3 节步长界，则 $d=\eta\phi_1\delta W_1g_1$，$C\le L\|d\|^2\le (L\eta\phi_1\delta/\varepsilon)P\le P$。因此在这个安全步长下，**第一步限速严格少降**。这不是对以后各步的断言。

沿第 4 节 B 的实际轨迹，每步只比较这一次开、关限速的终点，下一步仍从限速后的点出发。[区间核对](../tests/test_hamiltonian_clock.py)显示：前 100 步中只有第 68–85 步限速使终点更低，此时 $q>0.9999$，每步受益不到 $10^{-10}$；而第 10 步限速使终点损失高出 $5\times10^{-4}$ 以上。这里它在最需要抑制过冲时已接近放行。**这些单步差不能相加当成两条轨迹的损失差**；也不能由此排除限速在大步长或异常动量下的保护作用。
