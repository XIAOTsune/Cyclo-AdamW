# 横向转向能否不做功？从反对称端口到秩 2 Cayley 旋转

[折射总账 §3–4](hamiltonian_refraction.md) · [2.2 介质响应](medium_response.md) · [宽度盲区](width.md) · [代数与数值核对](../tests/test_hamiltonian_rotation.py)

**研究札记，不是 2.2.0 的更新规则。** 可以在同一个哈密顿量下改变方向而不付出额外的能量项。关键是：**先在当前度规下转动旧动量，再吸收新梯度，用所得的新动量同时计算折射和位移。** 等动能面规定了能往哪里转，却没有指定该往哪边转。只要在求根前确定旋转，第 3 节的能量界与选角规则无关；第 4 节给一个可与 2.2 逐项对照的变分选择；第 5 节检验它会不会选错。

## 1. 同一个哈密顿量，两类运动

沿用[主文第 3 节](hamiltonian_refraction.md)。取 $0\le\beta<1,\ \eta,\kappa>0$ 和正的可微非减凹反馈 $\phi$。记 $\delta=1-\beta>0$，$\alpha=\eta/\delta$，$h=m_{t-1}$，$W=D_t^{-1}$，$\langle a,b\rangle_W=a^\top Wb$。在**这一步**冻结正定对角阵 $D_t$，不对其求空间导数。定义

$$
\begin{aligned}
\ell(m)&=\sqrt{1+\|m\|_W^2/\kappa^2},\quad q(m)=1/\ell(m),\quad
\Phi_t(m)=\kappa^2(\ell(m)-1),\\
\mathcal H_t(\theta,m)&=f(\theta)+\alpha\phi(f(\theta))\Phi_t(m),\qquad H_t^{\rm rel}=\mathcal H_t(\theta_t,h).
\end{aligned}
$$

$m$ 累积的是**正**梯度，位移取负号。用无量纲步时写出一组与该符号和尺度匹配的端口哈密顿方程：

$$
\binom{\dot\theta}{\dot m}=
\begin{pmatrix}0&-\delta I\\ \delta I&\Omega\end{pmatrix}
\binom{\nabla_\theta\mathcal H_t}{\nabla_m\mathcal H_t}
-\binom{0}{\delta m},\qquad \Omega^\top=-\Omega .
$$

整个互连矩阵反对称，故 $\dot{\mathcal H}_t=-\delta m^\top\nabla_m\mathcal H_t=-\eta\phi q(m)\|m\|_W^2$。这里把 $\Omega$ 作为额外的**无功互连**，不是从标量 $\mathcal H_t$ 唯一反推它。反对称性不保证 Jacobi 恒等式，也不意味着历史依赖的整步映射是辛的。下面用离散梯度直接验算本模型。

**先分出纯转向。** 固定 $\theta=\theta_t$，只保留 $\dot m=\Omega_t\nabla_m\mathcal H_t$。令 $r$ 为此子步的输出，$\Omega_t$ 在此子步内固定（把子步时长吸收到它里面）。由平方差分解，

$$
\bar\nabla_m\mathcal H_t(h,r)=\alpha\phi_t\,\frac{W(r+h)}{\ell(r)+\ell(h)},\qquad
(r-h)^\top\bar\nabla_m\mathcal H_t=\alpha\phi_t[\Phi_t(r)-\Phi_t(h)].
$$

取 $r-h=\Omega_t\bar\nabla_m\mathcal H_t$，左边为零，故 $\ell(r)=\ell(h)$。于是看似非线性的子步在白化坐标 $x=W^{1/2}h,\ x'=W^{1/2}r$ 中变成

$$
 x'-x=S(x'+x),\qquad S=\frac{\alpha\phi_t q(h)}{2}W^{1/2}\Omega_t W^{1/2},\qquad S^\top=-S.
$$

注意这里用的是**旧**动量的 $q(h)$。反对称的是端口矩阵 $\Omega_t$，作用在原动量上的生成元则正比于 $\Omega_t W$，满足 $(\Omega_t W)^\top W+W(\Omega_t W)=0$。直接在原坐标用欧氏旋转通常会改变动能。

**与主文 §1 的各向异性力区分。** 若真把 $W$ 当作位置的函数，沿轨迹有 $d\|m\|_W^2/dt=2m^\top W\dot m+m^\top\dot Wm$。纯转向只让第一项中的转向贡献为零，不能抵消任意 $m^\top\dot Wm$。所以这里没有恢复完整的空间度规导数；换度规必须在 §3.2 单独记账。

## 2. 秩 2 的是生成元，不是旋转矩阵

因 $\|(I-S)z\|^2=\|z\|^2+\|Sz\|^2$，$I-S$ 总可逆。由 $(I-S)^\top=I+S$ 及两因子可交换，

$$
 Q=(I-S)^{-1}(I+S),\quad Q^\top Q=I,\quad \det Q=1,\qquad
 R_t=W^{-1/2}QW^{1/2},\quad R_t^\top W R_t=W.
$$

故 $r=R_t h$ 确实满足未化简的离散梯度方程，且唯一。保留的是 $\Phi_t(r)=\Phi_t(h)$ 与 $q(r)=q(h)$，不是加入梯度后的 $q_t$。也可反向指定 $S$，用 $\Omega_t=2W^{-1/2}SW^{-1/2}/(\alpha\phi_t q(h))$ 给出等效冻结端口，实际无需组装它。

取白化空间一对正交单位向量 $u,v$，令 $J=vu^\top-uv^\top$，$P=uu^\top+vv^\top$，$S=aJ$。由 $Ju=v,\ Jv=-u,\ J^2=-P$，解二维系统得

$$
\boxed{Qx=x+\frac{2a}{1+a^2}\big[v(u^\top x)-u(v^\top x)\big]
-\frac{2a^2}{1+a^2}\big[u(u^\top x)+v(v^\top x)\big].}
$$

平面内转角 $2\arctan a$，正交补不变。$R_t$ 满秩，$S$ 和 $R_t-I$ 的秩至多为 2。对角白化、两个点积、向量线性组合和逆白化共 $O(n)$；这是给定平面和角度后的成本，不含获取横向观测的成本。有限 $a$ 不能精确表示半圈；$a=0$ 或没有独立的第二方向时可取恒等。若由数据选平面，正交性是对每次**选定的矩阵**而言，不是对非线性映射 $h\mapsto R_t(h)h$ 的雅可比而言。

## 3. 嵌入折射更新：精确差分与驻点界

### 3.1 先转旧动量，再解一个标量

先用已知的 $D_t,h,g_t$ 和历史确定 $R_t$，**不随待解的 $s_t$ 改变**。记 $r=R_t h$。对剩下的方程，阻尼取 $r$，两偏导同取 $(\theta_t,m_t)$：

$$
\begin{aligned}
 m_t-r&=-\delta r+\delta\nabla_\theta\mathcal H_t(\theta_t,m_t),
 &\theta_{t+1}-\theta_t&=-\delta\nabla_m\mathcal H_t(\theta_t,m_t),\\
 m_t&=\beta r+\delta s_t g_t,
 &\theta_{t+1}&=\theta_t-\eta\phi_t q_t Wm_t,\\
 s_t&=1+c_t\Phi_t(m_t),\qquad c_t=\alpha\phi'(U_t),
 &q_t&=q(m_t).
\end{aligned}
$$

$\|\nabla\Phi_t(m)\|_{W^{-1}}=q(m)\|m\|_W<\kappa$，故不动点右端的 Lipschitz 常数仍至多为 $\chi_t=\eta\phi'(U_t)\kappa\|g_t\|_W$。当 $\chi_t<1$ 时在 $[1,\infty)$ 上有唯一解。由 $\Phi_t(\beta r)\le\Phi_t(h)$ 得

$$
 1\le s_t\le\frac{1+c_t\Phi_t(h)}{1-\chi_t}.
$$

实际求解令 $d=\delta g_t,\ p=\beta r+d,\ z=s_t-1\ge0$，则 $m_t=p+zd$。$c_t=0$ 直接取 $z=0$；否则平方 $1+z/(c_t\kappa^2)=\ell(p+zd)$：

$$
 Az^2+2Bz-C=0,\quad
 A=1-\chi_t^2,\quad B=c_t\kappa^2(1-c_t\langle p,d\rangle_W),\quad C=c_t^2\kappa^2\|p\|_W^2.
$$

$A>0$ 时，$C=0$ 取 $z=0$；$C>0$ 令 $T=\sqrt{B^2+AC}$，取 $z=C/(T+B)$（$B\ge0$）或 $z=(T-B)/A$（$B<0$），避开相近数相减。非负根满足未平方的等式。向量内积需 $O(n)$，归约后标量求根为 $O(1)$。旋转一般会改变 $\langle r,g_t\rangle_W$，所以要重算 $s_t,q_t$。若让 $R_t$ 依赖试探的 $s_t$，仅凭保范不能沿用这个压缩常数和二次方程。

### 3.2 精确差分：旋转项在哪里消失？

略去本步下标，写 $m=m_t,\ s=s_t,\ q=q_t,\ v=\nabla\Phi_t(m)=qWm,\ \Delta U=U_{t+1}-U_t$。保留三个余项而不急着放缩：

$$
\begin{aligned}
 B_t&=\Phi_t(r)-\Phi_t(m)-\langle v,r-m\rangle,\\
 E_f&=\Delta U+\eta\phi_t\langle g_t,v\rangle,\\
 E_\phi&=\phi_t+\phi'(U_t)\Delta U-\phi_{t+1}.
\end{aligned}
$$

$B_t\ge0$ 是凸动能的 Bregman 余项（$\Phi_t+\kappa^2$ 是 $\kappa$ 乘以向量 $(\kappa,W^{1/2}m)$ 的范数），凹反馈给出 $E_\phi\ge0$；$E_f$ 暂不定号。把 $m-\beta r$ 拆成 $\beta(m-r)+\delta m$，用 $\Phi_t(r)=\Phi_t(h)$，得到

$$
\begin{aligned}
 \langle m-\beta r,v\rangle
 &=\beta[\Phi_t(m)-\Phi_t(r)+B_t]+\delta[\Phi_t(m)+\kappa^2(1-q)]\\
 &=\Phi_t(m)-\Phi_t(h)+\delta[\Phi_t(h)+\kappa^2(1-q)]+\beta B_t.
\end{aligned}
$$

另一方面，$s\Delta U=sE_f-\alpha\phi_t\langle m-\beta r,v\rangle$。在 $H_{t+1}^{\rm rel}-H_t^{\rm rel}$ 中先分出换度规的差，再把 $\phi_{t+1}-\phi_t$ 写成 $\phi'(U_t)\Delta U-E_\phi$。由 $s=1+c_t\Phi_t(m)$ 得**等式**：

$$
\boxed{\begin{aligned}
 \Delta H^{\rm rel}
 &=-\eta\phi_t[\Phi_t(h)+\kappa^2(1-q)]-\alpha\beta\phi_t B_t\\
 &\quad +sE_f-\alpha\Phi_t(m)E_\phi+\mathcal D_t,\\
 \mathcal D_t&=\alpha\phi_{t+1}[\Phi_{t+1}(m)-\Phi_t(m)].
\end{aligned}}
$$

若 $s$ 没解准，右侧还要加 $(1+c_t\Phi_t(m)-s)\Delta U$。若子步输出 $r$ 没有保范，右侧还要加 $\alpha\beta\phi_t[\Phi_t(r)-\Phi_t(h)]$。所谓**零成本**仅指后一项严格为零：转向仍要计算，且会改变 $m,s,q,B_t$ 和访问的终点，整步能量不必与直行相同。

对 $L$-光滑的目标及 $D_t\succeq\varepsilon I$，有 $E_f\le L\eta^2\phi_t^2\|v\|_2^2/2\le L\eta^2\phi_t^2 q^2\|m\|_W^2/(2\varepsilon)$。由 $\kappa^2(1-q)=q^2\|m\|_W^2/(1+q)$ 得

$$
\Delta H^{\rm rel}\le -\eta\phi_t\!\left[\Phi_t(h)+\left(\frac1{1+q}-\frac{sL\eta\phi_t}{2\varepsilon}\right)q^2\|m\|_W^2\right]-\alpha\beta\phi_t B_t+\mathcal D_t.
$$

这就是[主文 §3](hamiltonian_refraction.md)的界，另保留了一个非正项。**该项直行也有**，不能解释为转向带来的额外收益。

### 3.3 不限制转角的确定性驻点界

假设精确全梯度、$f\ge0$ 且梯度为 $L$-Lipschitz（$L>0$），$\phi$ 可微、凹、非减且 $\phi(0)>0$，$m_0=0$，$0\le\beta<1$，$\varepsilon I\preceq D_t\preceq D_{t+1}\preceq\bar D I$。$\kappa,\eta$ 为正常数，不含偏差修正、权重衰减或其他门控。令 $H_1=f(\theta_1),\ M_\phi=\phi(H_1),\ M_{\log}=\phi'(0)/\phi(0)$。沿用原条件

$$
 \eta\phi'(0)\kappa\sqrt{2LH_1/\varepsilon}\le\tfrac12,\qquad
 \eta\le\frac{\varepsilon}{4LM_\phi(1+M_{\log}H_1)}.
$$

若 $H_t^{\rm rel}\le H_1$，则 $U_t\le H_1$。在 $\theta_t-g_t/L$ 用光滑上界和非负下界可得 $\|g_t\|_2^2\le2LU_t$，故 $\chi_t\le1/2$。又 $c_t\Phi_t(h)=(\phi'(U_t)/\phi_t)(H_t^{\rm rel}-U_t)\le M_{\log}H_1$。由 §3.1，$1\le s_t\le2(1+M_{\log}H_1)$，所以 §3.2 括号中的系数至少为 $1/2-1/4=1/4$。$D_{t+1}\succeq D_t$ 给出 $\mathcal D_t\le0$，归纳闭合。相加得

$$
 \sum_{t\ge1}\left[\Phi_t(m_{t-1})+\tfrac14 q_t^2\|m_t\|_{W_t}^2\right]
 \le C_H:=\frac{H_1}{\eta\phi(0)},\qquad W_t=D_t^{-1}.
$$

**不必先假设 $q_t$ 有正下界。** 由 $\|h\|_{W_t}^2=2\Phi_t(h)+\Phi_t(h)^2/\kappa^2$ 及 $\|r_t\|_{W_t}=\|h\|_{W_t}$，$\sum_t\|m_{t-1}\|_2^2$ 和 $\sum_t\|r_t\|_2^2$ 各自至多为 $\bar D(2C_H+C_H^2/\kappa^2)$。因此 $m_t\to0$，$W_t\preceq I/\varepsilon$ 给出 $q_t\to1$。再由 $\delta s_t g_t=m_t-\beta r_t$，

$$
 \sum_{t\ge1}\|g_t\|_2^2\le
 \frac{2(1+\beta^2)\bar D}{\delta^2}\left(2C_H+\frac{C_H^2}{\kappa^2}\right),\qquad
 \min_{1\le t\le T}\|g_t\|_2^2=O(1/T).
$$

这只证明趋于驻点意义下的梯度消失，并不保证参数序列收敛。允许大角度、依赖历史甚至依赖当前梯度，靠的是**旧动量保范**，没有套用 [2.2 的对称正定方向界](stationarity.md)。

### 3.4 量纲、顺序和失效边界

- 设损失和参数的单位分别为 $E,\Theta$，则 $[g]=[m]=[D]=[\Phi]=[\kappa^2]=E/\Theta$，$[\eta]=[\alpha]=\Theta$，$[\Omega]=E/\Theta^2$，$[\mathcal H]=E$；$S,R,s,q,\chi$ 无量纲。固定 $\eta,\beta,\kappa_0$，把 $(f,g,h,y,D,\varepsilon,U_0,E_\star,L)$ 同乘 $\lambda_s>0$。由 $\kappa^2=\kappa_0^2 E_\star/\eta$，$\kappa^2$ 同倍变换，$\phi$ 不变，$\phi'$ 除以 $\lambda_s$。白化向量同乘 $\sqrt{\lambda_s}$。若白化空间的有向平面和转角对该缩放不变，等效 $\Omega$ 同乘 $\lambda_s$，$R,s,q,\Delta\theta$ 不变，$\Phi,B_t,H^{\rm rel},\Delta H^{\rm rel}$ 同乘 $\lambda_s$。任意给定数值的固定端口未必满足这条协变律。
- **顺序反例。** $f(\theta)=\|\theta\|^2/2,\ \theta_1=e_1,\ m_0=0,\ D=I,\ \beta=\gamma=0,\ \kappa=1,\ \eta=1/8$。满足 §3.3 条件。若先得到 $m_1=g_1=e_1$，再把它保范地转成 $e_2$ 才位移，则 $q_1=1/\sqrt2$，$\Delta H^{\rm rel}=\eta^2/4+\eta(\sqrt2-1)>0$。动能没变，但用于位移的速度与吸收梯度时的速度不再相同。正确的前置法在 $\beta=0$ 时则**完全不起作用**。
- **压缩临界。** 取 $D=1,\beta=0,g=1,\kappa=c_t=1$，则 $\chi=1$，方程变成 $s=\sqrt{1+s^2}$，无有限解。不能把严格小于换成小于等于。
- **度规回落。** $D_{t+1}\prec D_t$ 且 $m_t\ne0$ 时 $\mathcal D_t>0$。保的是本步的范数，不能替下一步支付换度规的代价；§5 给出一个增能数值例子。

## 4. 转多少？把单侧法向惩罚放到等动能球面上

只给径向动能和非零白化动量 $x$，要求规则在正交换基下等变，则输出必须被所有保持 $x$ 的正交变换固定，只能落在 $\operatorname{span}\{x\}$ 上。保范后只剩 $\pm x$，再要求从恒等连续变化就只能是 $x$。**等动能面本身没有横向箭头。** 可以用梯度、割线或额外观测补方向；以下选择的用意是隔离与 2.2 的差别。

### 4.1 同一个惩罚，两个不同的变分问题

在[介质响应 §1–3](medium_response.md)的可比历史条件下，令 $\Delta\theta_{\rm prev}=\theta_t-\theta_{t-1}$，

$$
 y=g_t-g_{t-1},\quad P=-g_{t-1}^\top\Delta\theta_{\rm prev},\quad F=U_{t-1}-U_t,
 \qquad b=a_0[1-\operatorname{clip}(F/P,0,1)],\qquad 0\le a_0<1.
$$

只在 $P$ 可靠且为正时算比值，否则取 $b=0$。若 $y=0$ 或 $h=0$，直接返回 $h$。其余情形令 $x=W^{1/2}h,\ \rho=\|x\|,\ w=W^{1/2}y/\|W^{1/2}y\|$。运动符号为负，只有 $w^\top x<0$ 才是迎向。定义单侧惩罚

$$
 V(X)=\tfrac12[-w^\top X]_+^2.
$$

**2.2 的同输入算子。** 把方向 $d=Wh$ 白化成 $D_t^{1/2}d=x$。在这个坐标里，2.2 的局部问题是最小化 $\tfrac12\|Z-x\|^2+\tfrac b{1-b}V(Z)$。迎向时解为 $Z_b=x-b(w^\top x)w$，否则为 $x$。这里为了比较先给两个算子同一个输入；**实际 2.2 输入是更新且偏差修正后的 $\hat m_t$，不是 $h$**，且只改本次提案，不写回矩。

**等动能的变分选择。** 不直接给上述极小化问题加球面约束，而是在 $\|X\|=\rho$ 上用同一个 $V$ 做瞬时最速下降，以无量纲 $\tau$ 参数化：

$$
\begin{aligned}
 \dot X&=\arg\min_{X^\top v=0}\{\tfrac12\|v\|^2+\nabla V(X)^\top v\}
 =-\left(I-\frac{XX^\top}{\rho^2}\right)\nabla V(X)\\
 &=\frac{X\nabla V(X)^\top-\nabla V(X) X^\top}{\rho^2}\,X,\qquad X(0)=x.
\end{aligned}
$$

最后一行就是秩至多 2 的反对称生成元。$d\|X\|^2/d\tau=0$，$dV/d\tau=-\|\dot X\|^2\le0$；降低的是所选惩罚，并非真实损失。在迎向侧 $\nabla V(X)=(w^\top X)w$，先解线性流 $\dot Z=-ww^\top Z$，再归一化：

$$
 Z(\tau)=x-(1-e^{-\tau})(w^\top x)w,\qquad X(\tau)=\rho\,\frac{Z(\tau)}{\|Z(\tau)\|}.
$$

因为 $w^\top Z(\tau)=e^{-\tau}w^\top x<0$，沿途不换侧。对归一化求导恰好投去径向分量，得到上一式。取 $\tau=-\log(1-b)$ 使未归一化的法向倍率与 2.2 一致，因而

$$
 \boxed{r=W^{-1/2}\rho\,\frac{Z_b}{\|Z_b\|}
 =\frac{\|h\|_W}{\|\tilde h\|_W}\,\tilde h,\qquad
 \tilde h=h-b\,y\,\frac{y^\top Wh}{y^\top Wy}\quad(y^\top Wh<0).}
$$

非迎向侧取 $r=h$。同一输入下方向与收缩提案一致；收缩丢掉的范数平方为 $b(2-b)(w^\top x)^2$，转向则把长度补回，**也会放大切向分量**。$F/P$、判侧、白化单位法向和 $\tau$ 都满足 §3.4 的缩放要求。这是由额外的局部变分准则选出的端口，不是说 $\mathcal H_t$ 决定了 $V$、$b$ 或最佳转角。

### 4.2 从流的两个端点读出一个有限 Cayley 变换

把起终单位向量记为 $u_0=x/\rho,\ u_1=Z_b/\|Z_b\|$（这里不是 §2 的正交基）。令 $d_*=u_0^\top u_1,\ K=u_1u_0^\top-u_0u_1^\top$。因 $b<1$，$x^\top Z_b\ge(1-b)\rho^2>0$，故 $d_*>0$。由 $K^3=-(1-d_*^2)K$，直接相乘可得

$$
 S=\frac{K}{1+d_*},\qquad Q=(I-S)^{-1}(I+S)=I+K+\frac{K^2}{1+d_*},\qquad Qu_0=u_1.
$$

这为 §1 给出了**同一终点的冻结端口**，不要求连续流的瞬时生成元恒定。只需作用在 $h$ 时，用 §4.1 的归一化公式即可。要作用于别的向量时，用两次 $Kz=u_1(u_0^\top z)-u_0(u_1^\top z)$，不必归一化接近零的横向残差。

**最大转角和奇点。** 在迎向侧记 $t_N=(w^\top x)^2/\rho^2$，转角 $\vartheta\in[0,\pi/2)$。分解法向和切向可得

$$
 \sin^2\vartheta=\frac{b^2t_N(1-t_N)}{1-b(2-b)t_N}\le\frac{b^2}{(2-b)^2},
$$

因为分母减去 $(2-b)^2t_N(1-t_N)$ 恰为 $[1-(2-b)t_N]^2$。$b>0$ 时在 $t_N=1/(2-b)$ 取等。纯法向、纯切向、一维、无历史或 $b=0$ 时此规则都不转；纯法向时 2.2 仍可减速，而等动能方案不能。$\|Z_b\|\ge(1-b)\rho$，故 $b\uparrow1$ 时近法向归一化会变敏感；强行取 $b=1$ 且纯法向会除零。

## 5. 两块地形：保长能否消除误判？

沿用[介质响应 §5](medium_response.md)的严格凸二次族和已走的线：

$$
 f_c(x_1,x_2)=4-3x_1-x_2+\tfrac43x_1^2+\tfrac c2(2x_1-3x_2)^2,\quad c>0,\qquad
 (0,0)\longrightarrow(3/4,1/2).
$$

这里 $c$ 是地形参数，不是折射系数 $c_t$。整段来路上附加项及其梯度为零。两端 $g_1=(-3,-1),\ g_2=(-1,-1)$，故 $y=(2,0),\ P=11/4,\ F=2$，取 $a_0=1/2$ 得 $b=3/22$。下一步若位移为 $(X,Y)$，终点损失为

$$
 \mathcal L_c(X,Y)=2-X-Y+\tfrac43X^2+\tfrac c2(2X-3Y)^2.
$$

### 5.1 同提案，只比较两个算子

原例使用 $\beta_1=0$，$D_2=2I$，无门控。取同一个输入 $\hat m_2=(-1,-1)$ 比较门控前提案。记 $\Delta$ 为相对原提案的**终点损失差**（负数更好）。

| 作用在同一输入上的算子 | 位移 $(X,Y)$ | 位移的 $D_2$-范数平方 | $\Delta$ |
| --- | --- | --- | --- |
| 原提案 | $(1/2,1/2)$ | $1$ | $0$ |
| 2.2 单侧收缩 | $(19/44,1/2)$ | $845/968$ | $(75c-16)/968$ |
| §4 等动能旋转 | $(19,22)/\sqrt{1690}$ | $1$ | $804/845-41/\sqrt{1690}+723c/6760$ |

例如最后一行的斜率是 $[(2\cdot19-3\cdot22)^2/1690-1/4]/2=723/6760$。收缩的胜负临界为 $16/75$；旋转的临界为 $(41/\sqrt{1690}-804/845)\cdot6760/723\approx0.42873578$。

| $c$ | 2.2 收缩减原提案 | 旋转减原提案 | 三者中损失最低 |
| --- | ---: | ---: | --- |
| $1/10$ | $-17/1936$ | $-0.03515917$ | 旋转 |
| $1/3$ | $9/968$ | $-0.01020355$ | 旋转 |
| $1$ | $59/968$ | $+0.06109823$ | 原提案 |

$c=1$ 时旋转还略差于收缩。根式比较可将正项移到同侧后平方，用有理数确定次序。这组数字隔离的是**同方向、不同长度**的效应，不能据此把旋转放在新动量上。若原样照搬 $\beta=0$ 到 §3，旧动量前的系数为零，无论怎样转它都不会改变位移。

### 5.2 从零动量重走同一来路，再做完整的折射更新

为排除“只对一个手造状态有效”，改用下面这组**研究模型**参数，仍在上述两块地形上从原点起步：

$$
 D=\operatorname{diag}(2,1),\quad\beta=1/2,\quad\eta=8/7,\quad
 \gamma=1/2,\quad U_0=3/2,\quad E_\star=11/2,\quad \kappa^2=77/32,\quad m_0=0.
$$

首步 $\phi_1=1$，$\chi_1=1/\sqrt7<1$。代入未平方方程可验 $s_1=7/6,\ q_1=3/4,\ h=m_1=(-7/4,-7/12)$，故 $-\eta\phi_1 q_1D^{-1}h=(3/4,1/2)$，恰好到达原例第二观测点。现在 $\phi_2=\sqrt{7/11}$，$\chi_2=\sqrt3/7<1$。仅在第二步分岔：

$$
 r_I=h,\qquad
 r_R=-\sqrt{\frac{5324}{4217}}\left(\frac74\cdot\frac{19}{22},\frac7{12}\right).
$$

根号是 §4.1 的补长因子：$\|h\|_W^2/\|\tilde h\|_W^2=5324/4217$。对任一分支令 $(u,v)=-r,\ C=c_2\kappa^2=\sqrt{11/28},\ s=s_2$，则 $m_2=-(u+s,v+s)/2$。由 §3.1，

$$
\begin{aligned}
 &(s-1)^2+2C(s-1)-\frac{(u+s)^2+2(v+s)^2}{49}=0,\qquad s\ge1,\\
 &q_2=\frac{C}{C+s-1},\qquad (X,Y)=\frac{(u+s,\,2(v+s))}{7(C+s-1)}.
\end{aligned}
$$

| 第二步 | $s_2$ | $q_2$ | 位移 $(X,Y)$ | $\mathcal L_{1/10}$ | $\mathcal L_1$ |
| --- | ---: | ---: | --- | ---: | ---: |
| 不转旧动量 | 1.21193609 | 0.74730986 | $(0.50449983,0.61156831)$ | 1.25738142 | 1.56418656 |
| 先转旧动量 | 1.21517966 | 0.74443093 | $(0.49431590,0.63478245)$ | 1.23862601 | 1.61596673 |

两种来路观测一致，故两支的位移各自都与 $c$ 无关。代入 $\mathcal L_c$，**转向减直行**约为 $-0.02659269818+0.07837287308c$，在 $c\approx0.33930998$ 翻号。两个原例上的严格区间为

$$
 -0.018756<\Delta_{1/10}<-0.018755,\qquad
 0.051780<\Delta_1<0.051781.
$$

**总账却都下降。** $H_1=4$，$H_2=2+(11/6)\sqrt{7/11}\approx3.46249406$，

$$
 H_3=\mathcal L_c+7(s_2-1)\sqrt{(2\mathcal L_c+3)/7}<3.1
 \qquad (c\in\{1/10,1\},\ r\in\{r_I,r_R\}).
$$

这里 $f_c$ 的最小值为 $71/48-1/(18c)$（令 $z=2x_1-3x_2$ 后分别配方），两例均非负。但 $\eta=8/7$ 超出 §3.3 的充分小步长范围；以上是**这两步的直接认证**，不是套用一般定理。若仅把记 $H_3$ 时的度规换成 $D_3=D/8$，其余不动，$c=1$ 的转向分支即变为 $H_3\approx8.76483>H_2$。

[核对脚本](../tests/test_hamiltonian_rotation.py)先用整数平方根给 $C$ 与补长因子作宽 $10^{-12}$ 的有理包围，再在宽 $10^{-10}$ 的 $s$ 区间两端验证多项式严格异号。由唯一性和分母正性向外包围 $X,Y,\mathcal L_c,H_3$，不靠打印小数判胜负。另用双精度检查离散梯度方程、未平方根、带符号总账、联合缩放和小步长多步界。

### 5.3 留给下一轮的量

记 $n=(2,-3)$，两支位移分别为 $d_R,d_I$。隐藏曲率对损失差的贡献正好是

$$
 c\,[n^\top(d_R-d_I)]\,[n^\top(d_R+d_I)/2].
$$

两个因子都不为零，而 $n$ 正交于全部来路。按[宽度判别条件](width.md)，历史不足以确定这一项。**保能解决了如何转，不解决何时值得转。** 下一轮比较历史割线与双粒子波前时，具体要问它们能否观测到这个双线性量，而不只是能否构造一个反对称矩阵。
