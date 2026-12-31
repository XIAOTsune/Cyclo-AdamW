# 从非均匀介质哈密顿量到相对论门控：理论推导札记

[创作故事](origin_story.md) · [算法定义](algorithm_design.md) · [介质响应](medium_response.md) · [钻头宽度](width.md) · [离散能量](energy.md) · [驻点证明](stationarity.md) · [横向保能转向](hamiltonian_rotation.md) · [损失改变惯性，还是改变时钟？](hamiltonian_clock.md) · [不预设平方根：一步的进展与灵敏度](hamiltonian_response.md) · [两步终点与记忆价值](hamiltonian_memory.md)

> **[理论论文工作稿](../paper/manuscript.md)** 按“单步目标 → 最优响应 → 真实下降反例 → 条件性耗散 → 两步终点与混合门槛”组织结果。本文保留发现顺序和备选模型；[论文工作区](../paper/README.md)记录各项主张的假设和核验入口。

> **研究状态说明 / Research ledger.** 本文档按时间与逻辑顺序记录 Cyclo-AdamW 2.2 之后的下一代底层理论推导，旨在把原本分离的损失反馈 $\phi$、方向修正 $z$ 与门控 $q$ 收拢到统一的变分与哈密顿力学结构中。文中的更新方程已通过精确代数与单步数值核对，**尚未并入当前 `src/cyclo_adamw.py`（2.2.0）默认实现**，也不构成训练性能声明。

---

## 0. 为什么要往底层再推一步？

> **先问优化目标：** 若不预设反馈和动能，[一步的进展与灵敏度](hamiltonian_response.md)给出一个候选变分原理。在二维及以上，固定相对误差预算并计入局部灵敏度，最大化最坏方向的预测下降会唯一确定整条位移响应；若要求真实下降，动量失准时答案会变。单步目标本身不确定记忆和度规。

> **再问历史的价值：** [两次查询的终点问题](hamiltonian_memory.md)把新旧梯度放进同一份灵敏度预算。在固定初始强度等条件下，只读新梯度若还不能到达最坏二次函数的底，保留旧梯度就能严格改善终点保证。若改为每次输入各有一份扰动预算，是否需要混合还取决于交叉矩上界。结论不要求牺牲第一步的最优下降，也没有推出固定 EMA 或 2.2.0 的完整更新。

> **回看这条主线：** 下面的“缺失”是相对于指定的机械能和正则耦合而言。若保留原始梯度的指数平均，把 $\phi$ 解释成局部时钟，[另一套可分离能量](hamiltonian_clock.md)也能给单边反馈建立离散耗散与驻点保证。两套模型在同一二次函数上，首次进入和稳定进入的先后次序相反。

在 2.2 中，实际更新 $\theta^+ = (1-\ell\lambda)\theta - \ell\phi q z$ 由 AdamW 骨架加上三个独立设计的局部模块拼装而成：全局损失反馈 $\phi$、单侧切线投影 $z$ 与张量作用量门控 $q$。每一层都有明确的保护界，但它们并非从**同一个物理作用量或能量函数**中自然生长出来。

如果我们把 Adam 的对角阵 $D(\theta)$ 视为参数流形上的局域各向异性度规，把损失反馈 $\phi(f(\theta))$ 视为共形折射因子，那么最速降线与几何光学折射可以在同一个**阻尼哈密顿系统**里汇合——并且会立刻暴露出哪些项在单点轨迹上可精确闭合，哪些项受限于[钻头的宽度](width.md)。

---

## 1. 连续时间：非均匀介质哈密顿量与缺失的对偶折射项

最速降线（费马原理 $\int ds/v$）是固定两端点的边值问题；优化器不知道终点，只能写成初值动力学。定义参数空间上的非均匀介质逆度规 $G(\theta)^{-1} \succ 0$ 与总机械能（哈密顿量）：

$$
H(\theta, p) = \underbrace{\frac{1}{2}\, p^\top G(\theta)^{-1} p}_{\text{动能 } K(\theta, p)} + \underbrace{f(\theta)}_{\text{势能 } U(\theta)}.
$$

引入线性耗散率 $\mu > 0$（避开反馈指数记号 $\gamma$），阻尼哈密顿方程为：

$$
\begin{cases}
\dot\theta = \nabla_p H = G(\theta)^{-1} p, \\[6pt]
\dot p = -\nabla_\theta H - \mu p = -\mu p - \nabla f(\theta) - \dfrac{1}{2}\nabla_\theta\!\big(p^\top G(\theta)^{-1} p\big).
\end{cases}
$$

沿任意轨迹求导，位置相关的度规变化项在 $\nabla_\theta H^\top \dot\theta$ 与 $\nabla_p H^\top \dot p$ 之间精确对消：

$$
\frac{dH}{dt} = \nabla_\theta H^\top \dot\theta + \nabla_p H^\top \dot p = -\mu\, p^\top G(\theta)^{-1} p = -2\mu K \le 0.
$$

- **对照 Adam：** 若令 $G(\theta) = D_t$ 并**删去**动量方程末尾的介质梯度项 $-\frac{1}{2}\nabla_\theta(p^\top G^{-1}p)$，所得方程正是连续时间的 Adam。删去该项会在能量账本上留下 $-\frac{1}{2}\dot\theta^\top \dot D \dot\theta$ 的泄漏。

### 代入损失反馈 $\phi(U)$：裂成两半的折射力

令 $U = f(\theta) \ge 0$，取共形–各向异性分解：

$$
G(\theta)^{-1} = \phi(U)\, D(\theta)^{-1}, \qquad \phi(U) = \left(\frac{U + U_0}{E_\star}\right)^\gamma \quad (U_0 > 0,\ E_\star > 0).
$$

此时 $K = \frac{1}{2}\phi(U)\, p^\top D(\theta)^{-1} p$。利用 $\phi'(U) = \gamma\frac{\phi(U)}{U + U_0}$ 对 $p^\top G(\theta)^{-1} p$ 求梯度，介质折射力自动裂成两项：

$$
\begin{cases}
\dot\theta = \phi(U)\, D(\theta)^{-1} p, \\[8pt]
\dot p = -\mu p - \left(1 + \gamma\dfrac{K}{U + U_0}\right)\nabla f(\theta) - \dfrac{1}{2}\phi(U)\,\nabla_\theta\!\big(p^\top D(\theta)^{-1} p\big).
\end{cases}
$$

1. **各向同性折射项 $\gamma\frac{K}{U+U_0}\nabla f(\theta)$（零额外开销、无需宽度）：**
   越往低处走，$U$ 减小，$\phi(U)$ 减小，等效折射率增大（慢介质）。当粒子带着较大动能 $K$ 斜向冲入低谷时，该项将动量额外拉向等高线法线 $-\nabla f(\theta)$，对应光进入慢介质向法线偏折。它是 2.2 中单边步长缩放 $\phi(U)$ 在能量守恒下的**对偶项**。
2. **各向异性折射项 $-\frac{1}{2}\phi(U)\nabla_\theta(p^\top D(\theta)^{-1}p)$（宽度边界）：**
   由于 $D(\theta)$ 依赖局域梯度或曲率，对其再求空间梯度涉及高阶横向导数 $\nabla_\perp(D^{-1})$。单点轨迹只能观测到它沿历史位移 $s$ 的切向差分，无法观测正交补 $V^\perp$ 上的分量——这从黎曼几何克氏符（Christoffel symbol）的角度重新解释了[钻头的宽度盲区](width.md)。

---

## 2. 离散化第一阶段：牛顿二次动能的精确总账 $H_{t+1} - H_t$

先隔离第一项闭式折射机制（暂不加入偏差修正与解耦权重衰减，保留时变正定对角阵 $D_t \succeq \varepsilon I$）。在时刻 $t$ 读到 $U_t = f(\theta_t) \ge 0$ 与 $g_t = \nabla f(\theta_t)$，用参数 $s_t > 0$ 统一表示动量侧的折射乘子：

$$
\begin{aligned}
m_t &= \beta m_{t-1} + (1 - \beta)\, s_t\, g_t, \\
\theta_{t+1} &= \theta_t - \eta\,\phi_t\, D_t^{-1} m_t,
\end{aligned}
\qquad 0 \le \beta < 1,\ \eta > 0,\ \phi_t = \phi(U_t).
$$

- $s_t \equiv 1$：对应 2.2 的单边损失反馈（只在步长乘 $\phi_t$，动量不加折射修正）；
- $s_t = 1 + \rho_t$：显式折射修正，$\rho_t := \frac{\eta\,\phi'(U_t)}{2(1-\beta)}\|m_{t-1}\|_{D_t^{-1}}^2$；
- $s_t = 1 + \rho_{t,\text{post}}$：半隐式折射修正，$\rho_{t,\text{post}} := \frac{\eta\,\phi'(U_t)}{2(1-\beta)}\|m_t\|_{D_t^{-1}}^2$。

定义第 $t$ 步更新前的**离散哈密顿能**（注意分母中的 $1-\beta$ 用于匹配 EMA 梯度权重）：

$$
H_t := U_t + K_t, \qquad K_t := \frac{\eta\,\phi(U_t)}{2(1-\beta)}\,\|m_{t-1}\|_{D_t^{-1}}^2, \qquad \|v\|_{D^{-1}}^2 := v^\top D^{-1} v.
$$

当 $m_0 = 0$ 时，$H_1 = f(\theta_1)$。在精确缩放 $(L, g, \varepsilon, U_0, E_\star) \mapsto c(L, g, \varepsilon, U_0, E_\star)$（$c>0$）下，$K_t$ 与 $U_t$ 同比例缩放，$\rho_t, \rho_{t,\text{post}}$ 严格无量纲。

### 主不等式推导

将动能差分拆为三部分：

$$
K_{t+1} - K_t = \frac{\eta(\phi_{t+1} - \phi_t)}{2(1-\beta)}\|m_t\|_{D_t^{-1}}^2 + \frac{\eta\,\phi_t}{2(1-\beta)}\!\left(\|m_t\|_{D_t^{-1}}^2 - \|m_{t-1}\|_{D_t^{-1}}^2\right) + \frac{\eta\,\phi_{t+1}}{2(1-\beta)}\, m_t^\top\!\left(D_{t+1}^{-1} - D_t^{-1}\right)m_t.
$$

1. **$0 \le \gamma \le 1$ 的凹性特权：**
   当 $0 \le \gamma \le 1$（含默认摆线指数 $\gamma = 1/2$）时，$\phi''(U) \le 0$，$\phi$ 在 $[0,\infty)$ 上为凹函数。无论该步是下坡（$U_{t+1} < U_t$）还是过冲上坡（$U_{t+1} > U_t$），切线不等式**同向成立**：
   $$
   \phi(U_{t+1}) - \phi(U_t) \le \phi'(U_t)(U_{t+1} - U_t).
   $$
   （若 $\gamma > 1$，$\phi$ 变为凸函数，上坡时该界反向，一阶折射无法单步控制动能膨胀。）

2. **动量做功对消：**
   利用 $L$-光滑性 $U_{t+1} - U_t \le -\eta\phi_t\langle g_t, D_t^{-1}m_t\rangle + \frac{L\eta^2\phi_t^2}{2}\|D_t^{-1}m_t\|_2^2$、关系式 $s_t g_t = \frac{m_t - \beta m_{t-1}}{1-\beta}$、范数界 $\|D_t^{-1}m_t\|_2^2 \le \frac{1}{\varepsilon}\|m_t\|_{D_t^{-1}}^2$ 及内积恒等式
   $$
   \langle m_t - \beta m_{t-1}, D_t^{-1} m_t\rangle = \frac{1}{2}\!\left(\|m_t\|_{D_t^{-1}}^2 - \|m_{t-1}\|_{D_t^{-1}}^2\right) + \frac{1-\beta}{2}\!\left(\|m_t\|_{D_t^{-1}}^2 + \|m_{t-1}\|_{D_t^{-1}}^2\right) + \frac{\beta}{2}\|m_t - m_{t-1}\|_{D_t^{-1}}^2,
   $$
   动能主差分精确抵消，得到涵盖全部 $s_t > 0$ 的**牛顿离散总账主不等式**：

$$
\begin{aligned}
H_{t+1} - H_t \le &-\frac{\eta\,\phi_t}{2}\!\left(1 - \frac{s_t L\eta\,\phi_t}{\varepsilon}\right)\|m_t\|_{D_t^{-1}}^2 - \frac{\eta\,\phi_t}{2}\|m_{t-1}\|_{D_t^{-1}}^2 - \frac{\eta\beta\,\phi_t}{2(1-\beta)}\|m_t - m_{t-1}\|_{D_t^{-1}}^2 \\
&+ \underbrace{\left(1 + \rho_{t,\text{post}} - s_t\right)(U_{t+1} - U_t)}_{\text{① 折射失配项 }\mathcal{M}_t}
+ \underbrace{\frac{\eta\,\phi_{t+1}}{2(1-\beta)}\, m_t^\top\!\left(D_{t+1}^{-1} - D_t^{-1}\right) m_t}_{\text{② 度规时变项 }\Delta_{D,t}}.
\end{aligned}
$$

### 三个直接推论与数值反例

- **单边反馈（$s_t = 1$）在爬坡时可使本节定义的机械能 $H$ 上升：**
  此时 $\mathcal{M}_t = +\rho_{t,\text{post}}(U_{t+1} - U_t)$。一旦谷底过冲爬坡（$U_{t+1} > U_t$），$U$ 的回升抬高了 $\phi(U)$，从而放大动能。
  **一维反例：** 取 $f(x) = \frac{1}{2}x^2$，$D = 1$，$\beta = 0.999,\ \eta = 0.002,\ \gamma = 0.5,\ U_0 = 5\times 10^{-4},\ E_\star = 0.5$。在 $x_t = -0.04$、残余动量 $m_{t-1} = 1.5$（向左爬坡，$U_t = 0.000800 \to U_{t+1} = 0.000806$）这一步：
  - 单边反馈（$s_t = 1$）：$H_{t+1} - H_t = \mathbf{+4.004\times 10^{-5} > 0}$（总机械能反升）；
  - 显式折射（$s_t = 1 + \rho_t \approx 45.13$）：$H_{t+1} - H_t = -2.305\times 10^{-4} < 0$；
  - 半隐式折射（$s_t = 1 + \rho_{t,\text{post}} \approx 44.93$）：$H_{t+1} - H_t = -2.293\times 10^{-4} < 0$。

- **半隐式折射是 $O(1)$ 标量一元二次方程：**
  令 $s_t = 1 + c_t\|m_t\|_{D_t^{-1}}^2$（$c_t = \frac{\eta\phi'(U_t)}{2(1-\beta)}$）可使 $\mathcal{M}_t \equiv 0$。代入 $m_t = \beta m_{t-1} + (1-\beta)s_t g_t$ 得标量二次方程：
  $$
  c_t(1-\beta)^2\|g_t\|_{D_t^{-1}}^2 s_t^2 + \Big(2\beta(1-\beta)c_t\langle m_{t-1}, D_t^{-1}g_t\rangle - 1\Big)s_t + \Big(1 + c_t\beta^2\|m_{t-1}\|_{D_t^{-1}}^2\Big) = 0.
  $$
  当 $\gamma = 0$ 且 $D$ 固定时，稳定条件简化为 $\eta \le \frac{\varepsilon}{L}$，不随 $\beta \to 1$ 退化（对比 [energy.md](energy.md) 中滞后李雅普诺夫函数的 $\eta < \frac{\varepsilon}{L(\beta/(1-\beta)+1/2)}$）。

- **度规时变项 $\Delta_{D,t}$：**
  若 $D_{t+1} \succeq D_t$（如 AMSGrad，介质只变硬不变软），则 $\Delta_{D,t} \le 0$ 自动耗散；若 $D_{t+1} \prec D_t$（普通 Adam 进入平坦区），$\Delta_{D,t} > 0$，恰为缺席的各向异性折射项留下的缺口。

### 暴露出的两个隐患

1. **谷底 $s_t$ 暴涨卡死步长：** 上述反例中 $U_t + U_0$ 极小而残余牛顿动能 $\propto \|m\|^2$ 较大，导致 $s_t \approx 45$，使步长条件 $\frac{s_t L\eta\phi_t}{\varepsilon} \le 1$ 变苛刻，且大步长下二次方程判别式可能为负（正反馈失稳）。
2. **$U_0 = 0$ 的慢尾巴陷阱与平滑饱和介质：** 若取幂律 $\phi(U) = (U/E_\star)^\gamma$ 且 $U_0 = 0$（无下界裁剪），在 $f(x)=\frac{1}{2}x^2$ 上 $\phi(U)\propto |x|^{2\gamma}$，$\gamma=1/2$ 时迭代退化为 $x_{t+1}\approx x_t - c x_t^2$，收敛率从几何级数退化为多项式尾部 $f(x_t)=\Theta(1/t^2)$。
   **平滑替代方案：** 若改用**饱和凹介质**
   $$
   \phi_{\rm sat}(U) = \phi_{\min} + (\phi_{\max} - \phi_{\min})\frac{U}{U + E_\star} \qquad (0 < \phi_{\min} < \phi_{\max}),
   $$
   则无需硬 `clip` 即处处光滑满足 $\phi_{\rm sat}(U)\in[\phi_{\min},\phi_{\max})$、严格凹（$\phi_{\rm sat}''(U) < 0$）、保住局部几何收敛，且对数斜率全局有界：$\sup_{U\ge 0}\frac{\phi_{\rm sat}'(U)}{\phi_{\rm sat}(U)} = \frac{\phi_{\max}-\phi_{\min}}{\phi_{\min}E_\star} < \infty$。

---

## 3. 离散化第二阶段：相对论有界波速哈密顿量与自生洛伦兹门控

为什么牛顿模型里 $s_t$ 会随动量二次方暴涨，且半隐式方程会出现无实根的抛物线失稳？因为牛顿动能 $\frac{1}{2}\|m\|^2$ 允许无限波速，而光学介质中的波包本来就受**局域波速上限**约束。

### 凸分析的极限与相对论动能

在 $\mathbb R^d$ 上，任何非常数的凸动能函数 $\Phi(m)$ 都不可能全局有上界，其最缓的渐近增长率就是**线性增长 $O(\|m\|)$**。取经典的相对论动能形状：

$$
\Phi(m) := \kappa^2\!\left(\sqrt{1 + \frac{\|m\|_{D^{-1}}^2}{\kappa^2}} - 1\right), \qquad \kappa > 0.
$$

- **低速退化：** 当 $\|m\|_{D^{-1}} \ll \kappa$（$\kappa \to \infty$）时，$\Phi(m) \to \frac{1}{2}\|m\|_{D^{-1}}^2$，无缝退化回第 2 节的牛顿模型。
- **自生洛伦兹门控（紫外速度上限）：** 对 $m$ 求梯度，速度映射自动长出一个连续标量门控 $q(m) \in (0, 1]$：
  $$
  \nabla_m \Phi(m) = q(m)\, D^{-1} m, \qquad q(m) := \frac{1}{\sqrt{1 + \|m\|_{D^{-1}}^2 / \kappa^2}} \in (0, 1].
  $$
  此时 $D$-范数下的有效步速 $\|q(m) D^{-1} m\|_D < \kappa$ 严格受限于“局域光速” $\kappa\phi(U)$。
- **与 2.2 门控的物理区分：**
  2.2 的固定阈值 $h_{DL}$ 属于**红外截断**（动量极小时抑制更新，类似静摩擦，易改变渐近尾部）；这里的洛伦兹因子 $q(m)$ 属于**紫外上限**（动量极大时平滑归一化，动量趋零时 $q(m)\to 1$，完全不干扰驻点附近的渐近收敛率）。它不检查 $\langle g, m\rangle$ 的符号，因此不等同于单向棘轮式的 `aligned` 门控。
- **量纲自洽定标：**
  为保持 $(L, g, \varepsilon, U_0, E_\star) \mapsto c(L, g, \varepsilon, U_0, E_\star)$ 下的精确轨迹不变性，令
  $$
  \kappa^2 := \kappa_0^2\,\frac{E_\star}{\eta},
  $$
  其中 $\kappa_0 > 0$ 为纯无量纲光速常数。此时 $\|m\|_{D^{-1}}^2 / \kappa^2 = \frac{\eta\|m\|_{D^{-1}}^2}{\kappa_0^2 E_\star}$ 严格无量纲。

### 相对论离散更新与精确能量对消

定义相对论离散哈密顿能：

$$
H_t^{\rm rel} := U_t + K_t^{\rm rel}, \qquad K_t^{\rm rel} := \frac{\eta\,\phi(U_t)}{1 - \beta}\,\Phi(m_{t-1}).
$$

第 $t$ 步更新为：

$$
\begin{aligned}
m_t &= \beta m_{t-1} + (1 - \beta)\, s_t\, g_t, \\
q_t &= \frac{1}{\sqrt{1 + \|m_t\|_{D_t^{-1}}^2 / \kappa^2}}, \\
\theta_{t+1} &= \theta_t - \eta\,\phi_t\, q_t\, D_t^{-1} m_t = \theta_t - \eta\,\phi_t\,\nabla_m\Phi(m_t).
\end{aligned}
$$

**关键凸性恒等式。** 由 $\Phi$ 的凸性，$\langle m_t - m_{t-1}, \nabla\Phi(m_t)\rangle \ge \Phi(m_t) - \Phi(m_{t-1})$。直接代数化简可得精确恒等式：

$$
\langle m, \nabla\Phi(m)\rangle - \Phi(m) = \kappa^2(1 - q(m)) \equiv \frac{q(m)^2}{1 + q(m)}\,\|m\|_{D^{-1}}^2 \ge \frac{1}{2}\, q(m)^2 \|m\|_{D^{-1}}^2.
$$

注意右侧恰含 $q_t^2 \|m_t\|_{D_t^{-1}}^2$，与位移 $-\eta\phi_t q_t D_t^{-1}m_t$ 产生的二阶光滑误差项 $\frac{L\eta^2\phi_t^2}{2\varepsilon} q_t^2 \|m_t\|_{D_t^{-1}}^2$ **同阶同因子**！将

$$
\langle m_t - \beta m_{t-1}, \nabla\Phi(m_t)\rangle \ge \big(\Phi(m_t) - \Phi(m_{t-1})\big) + (1 - \beta)\!\left[\frac{q_t^2}{1 + q_t}\|m_t\|_{D_t^{-1}}^2 + \Phi(m_{t-1})\right]
$$

与 $\phi(U)$ 的凹性不等式结合（记 $\rho_{t,\text{post}}^{\rm rel} := \frac{\eta\phi'(U_t)}{1-\beta}\Phi(m_t)$），动能主差分再次**精确归零**，得到**相对论离散总账主不等式**：

$$
\begin{aligned}
H_{t+1}^{\rm rel} - H_t^{\rm rel} \le &-\eta\,\phi_t\!\left(\frac{1}{1 + q_t} - \frac{s_t L\eta\,\phi_t}{2\varepsilon}\right) q_t^2 \|m_t\|_{D_t^{-1}}^2 - \eta\,\phi_t\,\Phi(m_{t-1}) \\
&+ \left(1 + \rho_{t,\text{post}}^{\rm rel} - s_t\right)(U_{t+1} - U_t)
+ \frac{\eta\,\phi_{t+1}}{1-\beta}\big(\Phi_{D_{t+1}}(m_t) - \Phi_{D_t}(m_t)\big).
\end{aligned}
$$

（当 $D_{t+1} \succeq D_t$ 时，$\Phi_{D_{t+1}}(m_t) \le \Phi_{D_t}(m_t)$，末项非正；固定 $D$ 时末项为零。且高速时 $q_t \to 0$，耗散系数 $\frac{1}{1+q_t}$ 反而从 $\frac{1}{2}$ 增大到 $1$。）

### 全局压缩与一元二次闭式根

在半隐式选择 $s_t = 1 + c_t^{\rm rel}\Phi(\beta m_{t-1} + (1-\beta)s_t g_t)$（其中 $c_t^{\rm rel} = \frac{\eta\phi'(U_t)}{1-\beta}$）下，失配项恒为零。与牛顿模型中右端随 $s_t^2$ 二次增长不同，相对论模型右端关于 $s_t$ **至多线性增长**，渐近斜率为 $\eta\phi'(U_t)\kappa\|g_t\|_{D_t^{-1}}$：

1. **存在唯一性与先验上界：** 只要 $\eta\,\phi'(U_t)\,\kappa\,\|g_t\|_{D_t^{-1}} < 1$，右端即为全局压缩映射，在 $[1, \infty)$ 上存在**唯一不动点** $s_t$。利用三角不等式 $\sqrt{1+(a+b)^2}\le\sqrt{1+a^2}+b$（$a,b\ge 0$），有显式先验界：
   $$
   1 \le s_t \le \frac{1 + \frac{\phi'(U_t)}{\phi(U_t)} K_t^{\rm rel}}{1 - \eta\,\phi'(U_t)\,\kappa\,\|g_t\|_{D_t^{-1}}}.
   $$
2. **闭式求解：** 若 $c_t^{\rm rel}=0$，直接取 $s_t=1$；否则将 $\frac{s_t - 1}{c_t^{\rm rel}\kappa^2} + 1 = \sqrt{1 + \|\beta m_{t-1} + (1-\beta)s_t g_t\|_{D_t^{-1}}^2 / \kappa^2}$ 两端平方，仍化为关于标量 $s_t$ 的一元二次方程，$O(1)$ 可解。
3. **归纳闭合与驻点收敛：** 对固定（或单调不减且有上界）的 $D_t \succeq \varepsilon I$、$m_0 = 0$，记 $H_1 = f(\theta_1)$，$M_\phi = \phi(H_1)$，$M_{\phi'} = \phi'(0)$，$M_{\log} = \phi'(0)/\phi(0)$。只需选取充分小的常数步长 $\eta > 0$ 使
   $$
   \eta\, M_{\phi'}\,\kappa\,\sqrt{\frac{2 L H_1}{\varepsilon}} \le \frac{1}{2}, \qquad
   \eta \le \frac{\varepsilon}{4 L M_\phi (1 + M_{\log} H_1)},
   $$
   即可由归纳法对一切 $t \ge 1$ 推出 $H_{t+1}^{\rm rel} \le H_t^{\rm rel} \le H_1$、$s_t \le 2(1 + M_{\log} H_1)$，并由级数累加得到 $\sum_{t=1}^\infty \Phi(m_{t-1}) < \infty$ 与 $\sum_{t=1}^\infty q_t^2 \|m_t\|_{D_t^{-1}}^2 < \infty$，从而 $\|m_t\|\to 0$、$q_t\to 1$、$\sum_{t=1}^\infty \|g_t\|_2^2 < \infty$（故 $\min_{1\le t\le T}\|g_t\|_2^2 = O(1/T)$）。

### 数值对照：同一爬坡反例中 $\kappa$ 如何驯服 $s_t$

沿用第 2 节同一组过冲爬坡状态（$f(x)=\frac{1}{2}x^2,\ D=1,\ x_t=-0.04,\ m_{t-1}=1.5,\ \beta=0.999,\ \eta=0.002,\ \gamma=0.5,\ U_0=5\times 10^{-4},\ E_\star=0.5$），固定其余参数仅调节光速上限 $\kappa$：

| 光速上限 $\kappa$ | 半隐式折射乘子 $s_t$ | 洛伦兹门控 $q_t$ | 净有效梯度乘子 $s_t q_t$ | 离散总账变化 $H_{t+1}^{\rm rel} - H_t^{\rm rel}$ |
| --- | --- | --- | --- | --- |
| $100.0$（近牛顿极限） | $44.9299$ | $0.9999$ | $44.9249$ | $-2.2927\times 10^{-4}$ |
| $1.00$ | $32.3962$ | $0.5554$ | $17.9934$ | $-1.2723\times 10^{-4}$ |
| $0.20$ | $11.2870$ | $0.1323$ | $1.4936$ | $-3.0324\times 10^{-5}$ |
| $0.05$ | $3.8421$ | $0.0334$ | $0.1281$ | $-7.6443\times 10^{-6}$ |

可以看到，随着 $\kappa$ 收紧，折射乘子 $s_t$ 与步长门控 $q_t$ 从同一个哈密顿量里联动收缩，净有效乘子 $s_t q_t$ 从 $44.9$ 平滑降到 $O(1)$ 乃至更小，同时每一步严格保持 $H_{t+1}^{\rm rel} - H_t^{\rm rel} < 0$。

---

## 4. 当前推导的边界与下一步待解问题

到这里，**“损失反馈 $\phi$ + 对偶斯涅尔折射 $s_t$ + 紫外速度门控 $q_t$”** 已经从单一哈密顿量 $H^{\rm rel}(\theta, p) = K^{\rm rel}(\theta, p) + f(\theta)$ 中完整导出并完成了确定性离散李雅普诺夫闭合。下面四个问题中，第 1 点的保能嵌入与反例已核对；其余三点仍待推导。

1. **横向保能转向（已闭合：反对称端口与秩 2 Cayley 变换）：**
   见[横向转向推导与双地形对照](hamiltonian_rotation.md)及[核对脚本](../tests/test_hamiltonian_rotation.py)。冻结 $D_t$，先令 $r_t=R_t m_{t-1}$，其中 $R_t^\top D_t^{-1} R_t=D_t^{-1}$，再解 $m_t=\beta r_t+(1-\beta)s_tg_t$。用同一个 $m_t$ 计算折射、门控和位移。只要旋转在求根前确定，$\Phi_{D_t}(r_t)=\Phi_{D_t}(m_{t-1})$ 使第 3 节的压缩界、离散总账上界和驻点结论原样保留，**不要求小转角**。反过来，转动新动量再位移，即使保范也可能增能。径向哈密顿量不唯一指定转向；用 2.2 单侧惩罚的球面梯度流选角，仍会在相同来路的两块地形上得到相反的相对收益。
2. **如何喂给 $\Omega$ 可靠的横向信息（宽度的实现机制）：**
   比较低秩历史割线子空间 $V_k = \operatorname{span}\{s_i\}$ 与多粒子耦合波前（2-particle wavefront / 对称扰动探测）在计算开销和曲率可观测性上的得失。
3. **与 AdamW 工程细节的精确耦合：**
   将一阶/二阶矩的偏差修正（$1-\beta_1^t,\ 1-\beta_2^t$）、$\beta_2 < 1$ 时 $D_t$ 回落的正余项控制，以及解耦权重衰减 $\lambda$ 纳入离散总账。
4. **随机小批次下的门控偏差：**
   由于 $q_t$ 和 $s_t$ 非线性依赖当前梯度 $g_t$，在随机采样下同样面临 [stationarity.md 第 3 节](stationarity.md) 揭示的选择偏差问题，需给出噪声模型下的稳态邻域界或解耦双样本/历史估计策略。
