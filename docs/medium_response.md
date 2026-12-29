# 介质不是地图：从上一步的落差推导下一步的转向

[故事](origin_story.md) · [视频脚本](video_script.md) · [完整更新规则](algorithm_design.md) · [驻点证明](stationarity.md) · [实现](../src/cyclo_adamw.py) · [代数测试](../tests/test_response.py)

**Cyclo-AdamW 2.2 · Optional directional response.** Compare the realized decrease with a first-order prediction for the last completed move. If it fell short, attenuate only the incoming component along a gradient secant in the Adam metric. This is a delayed, local decision, not a line search or a fastest-path solver. It is off unless the caller explicitly pairs comparable observations.

一支没有地图的钻头，怎么判断自己遇到了岩石？先问一个能回答的问题：**按出发时的坡度，这一步本该下降多少？走完之后，哪里的坡度变了？** 前者和实测值一起决定修正强度，后者提供一个可检验、也可能误导我们的方向。我们把这对观测叫作“介质响应”，不把它当作独立测得的材料属性。

## 1. 先把两次观测对齐

以下先假设损失与梯度都来自同一确定性目标 $f$。在第 $t$ 次有效更新开始时，已知 $L_t=f(\theta_t)$ 和 $g_t=\nabla f(\theta_t)$。记**已经走完**的位移为 $s=\theta_t-\theta_{t-1}$，与[驻点证明](stationarity.md)里的 $s_{t-1}$ 反号。定义

$$
P=-g_{t-1}^\top s,\qquad W=\sum_i|g_{t-1,i}s_i|,\qquad F=L_{t-1}-L_t,\qquad y=g_t-g_{t-1}.
$$

- $P$ 是起点切平面预言的下降，$F$ 是**原始损失**的下降，不用平滑后的 EMA。$W$ 是检查正负抵消时使用的绝对工作量。
- 在上一次 `step` 结束时计算 $P,W$，使用写回前后的参数差，包含各组学习率、门控、权重衰减和舍入的影响。只对发生更新的张量求和。
- 本次 `step` 才知道 $F,y$。我们不重做上一步，也不为候选方向试走一次。所谓“接触岩石的那一瞬间”，在这个接口里最早只能是**接触后的第一次观测**。

### 落差究竟测到了什么？

设 $f$ 在这段线附近二阶连续可微，$H_r=\nabla^2 f(\theta_{t-1}+rs)$。沿线积分一次得到梯度差，积分两次得到一阶预测误差：

$$
y=\int_0^1 H_r s\,dr,\qquad P-F=\int_0^1(1-r)s^\top H_r s\,dr.
$$

在二次函数上，$P-F=y^\top s/2$。在一般光滑目标上，二者的权重不同；即使梯度变化很大，标量误差也可能抵消。若梯度是 $L$-Lipschitz，则 $|P-F|\le L\|s\|^2/2$。**少降的那部分首先是线性预测的误差，不是测出了耗散的机械能。**

只凭落差不能转向。考虑 $f_\pm(x_1,x_2)=-2x_1+(x_1\pm x_2)^2/2$，沿 $(0,0)\to(1,0)$。两者起点梯度都是 $(-2,0)$，都预测降 $2$、实际降 $3/2$，但梯度差分别为 $(1,1)$ 和 $(1,-1)$。同一标量无法告诉我们横向的符号。

### 为什么还愿意用梯度差？

有一个“薄界面”模型能说清它的来历。设 $f(\theta)=h(\theta)+c[n^\top\theta-r]_+$，其中 $[x]_+=\max(x,0)$，$c>0$，$h$ 光滑。从负侧跨到正侧，两端都不在界面上，则

$$
y=\nabla h(\theta_t)-\nabla h(\theta_{t-1})+cn.
$$

当跨界的两点无限靠近同一界面点，第一项趋零，$y$ 才趋于有向法线的倍数。一般网络没有这样的保证；平滑区里的 $y$ 是沿途曲率的综合响应，张量分块 $y_j$ 还受到其他张量移动的影响。这里的“法向”只是局部模型的称呼。

## 2. 把落差变成有界的单侧修正

### 全局：此次信号值得相信吗？

仅在**连续有效更新**使用相同 `objective_id`、已过热身且 $P$ 足够大时，定义

$$
b=a\left(1-\operatorname{clip}(F/P,0,1)\right),\qquad 0\le a<1.
$$

其余情形取 $b=0$。$a$ 即 `response_strength`，默认 $1/2$，不是调优结果。达到或超过预期时不奖励加速；若没有下降甚至反升，最多用到上限 $a$。光滑时有 $b\le a\min(1,L\|s\|^2/(2P))$（$P>0$）。因此当预测下降与步长同阶且斜率不退化时，缩小上一步会让响应趋零。**这不适用于 $P$ 本身趋零过快的情形。**

实现要求 $F$ 有限且 $P>32\max(u_{t-1},u_t)\max(|L_{t-1}|,|L_t|,W)$。$u_t$ 取本次活跃参数和损失数据类型的最大 `finfo.eps`；非张量损失按 Python 双精度处理。这个系数是防止除以微小差值的启发式，不是浮点误差界，也不能检测采样噪声。若上一步的 $P,W$ 溢出，不保留该次历史。

### 每个张量：还在迎着这股变化往里走吗？

下面省略张量下标。令 $m=\hat m_t$ 为已做偏差修正的一阶矩，$D=\operatorname{diag}(\sqrt{\hat v_t}+\varepsilon)$，$d=D^{-1}m$。**实际候选运动指向 $-d$**，未计衰减。若有连续梯度历史、$y\ne0$ 且 $y^\top(-d)>0$，令 $b_j=b$，否则 $b_j=0$。取

$$
z=d-b_j D^{-1}y\,\frac{y^\top d}{y^\top D^{-1}y}.
$$

无历史或 $y=0$ 时直接用 $z=d$。代码先把 $y$ 除以最大绝对分量，正比例缩放不改变判定或投影；归约无效或修正溢出时退回原方向。这里假定 Adam 的基础计算本身有限。

**和光线有什么不同？** 对平界面，光从快介质斜射入慢介质时向法线偏折。在 $D$ 为单位矩阵、$y$ 就是真法线的理想情形，这里的操作反而缩短法向分量，保留切向分量，让运动更贴近界面。设来向和法线夹角为 $0<\psi<\pi/2$，则 $\tan\psi'=\tan\psi/(1-b_j)$。借鉴的是“局部信息能改变方向”这个问题，**不是**把慢介质代入折射定律。为什么选择这种偏转，见第 3 节的局部代价。

**顺序不能反过来。** 用 $z$ 而非 $d$ 重新计算 $A=\operatorname{mean}|g_i z_i|$、$S=\operatorname{mean}(g_i z_i)$、历史量及[门值](algorithm_design.md) $q$，最后执行

$$
\theta^+=(1-\ell\lambda)\theta-\ell\phi qz.
$$

只修改这一次交给门控的方向，不重写 Adam 的两个矩。单个张量的标量门值不能旋转它自己的方向，而这里可以。若张量只有一个坐标或 $d$ 恰与 $D^{-1}y$ 平行，修正只会减速。对多张量，分块方式会影响结果；全局落差也可能由别的张量造成。

## 3. 为什么是这个投影？

定义 $\|v\|_D^2=v^\top Dv$。固定当下的 $D,d,y\ne0,b$，在“尽量保留 Adam 提案”和“不要继续迎着变化走”之间选一个折中：

$$
\min_v\ \frac12\|v-d\|_D^2+\frac{b}{2(1-b)}\frac{[-y^\top v]_+^2}{y^\top D^{-1}y}.
$$

这是我们**选择**的严格凸局部代价，不是光学定律。若 $y^\top d\ge0$，$d$ 已使两项均为零。否则在 $y^\top v<0$ 一侧求导：

$$
D(v-d)+\frac{b}{1-b}\frac{y^\top v}{y^\top D^{-1}y}y=0.
$$

左乘 $y^\top D^{-1}$，得到 $y^\top v=(1-b)y^\top d<0$，确实落在该侧。代回就是上节的 $z$，也是唯一极小点。

**能保住什么？** 写 $d_N=D^{-1}y(y^\top d)/(y^\top D^{-1}y)$，则 $d_T=d-d_N$ 满足 $y^\top d_T=0$，且 $d_N,d_T$ 在 $D$ 度量下正交。于是 $z=d_T+(1-b_j)d_N$，

$$
y^\top z=(1-b_j)y^\top d,\qquad
\|d\|_D^2-\|z\|_D^2=b_j(2-b_j)\frac{(y^\top d)^2}{y^\top D^{-1}y}\ge0.
$$

这是**当前度量、门控前**的收缩，不是欧氏步长、跨步机械能或真实损失单调。更具体地，令 $w=D^{-1/2}y/\|D^{-1/2}y\|$，可写成

$$
z=M m,\qquad M=D^{-1/2}(I-b_jww^\top)D^{-1/2},\qquad
(1-a)D^{-1}\preceq M\preceq D^{-1}.
$$

无响应时取 $M=D^{-1}$。$M$ 依赖当前方向和历史，上式是逐步成立的矩阵界，不声称整个映射是线性的。这个界让[确定性驻点证明](stationarity.md)可以保留原阶；常数随 $a\to1$ 恶化。它只证明这类有界修正满足充分条件，不能证明这种选择优于不修正。若保留法向分量而不立即使用统一界，还能写出[依赖实际方向的单步能量判据](energy.md)。

## 4. 手算：预测降 2.75，实际降 2

取 $f(x_1,x_2)=4-3x_1-x_2+4x_1^2/3$，从 $(0,0)$ 出发。单张量，$\ell=\varepsilon=1$，$\beta_1=\beta_2=\lambda=\gamma=0$，没有热身或门控，$a=1/2$。这些数是为了算得清楚。

1. $g_1=(-3,-1)$，$D_1=\operatorname{diag}(4,2)$。第一次没有历史，走到 $(3/4,1/2)$。$P=3\cdot3/4+1/2=11/4$。
2. $L_1=4,L_2=2$，所以 $F=2$，$b=(1-8/11)/2=3/22$。$g_2=(-1,-1)$，$y=(2,0)$，$D_2=2I$。
3. $-d=(1/2,1/2)$，与 $y$ 内积为正。只收缩横向分量：$-z=(19/44,1/2)$。这一步不再与原提案平行。
4. 若改开门控，第一步仍放行（`fixed` 取 $h_{DL}=1$，自适应模式取 $\kappa=1$）。第二步 $A=S=41/88$，`fixed` 的 $q=41/88$，两种自适应模式的 $q=(41/88)/(11/8)=41/121$。见 `test_hand_calculated_turn_before_gate`。

## 5. 钻头有多宽？两个完全相同的来路，两个相反的答案

把上面的目标改成一族**严格凸且有下界**的二次函数：

$$
f_c(x_1,x_2)=f(x_1,x_2)+\frac{c}{2}(2x_1-3x_2)^2,\qquad c>0.
$$

原二次项控制 $x_1$，新增项控制与它线性独立的方向，故 Hessian 正定。第一段路全在 $2x_1=3x_2$ 上，新增项及其梯度沿整条线都为零。哪怕在这条线上多看几次损失和梯度，也无法分辨 $c$。保持 `gate="none"`，从相同的第二个观测点出发：

| 第二步 | 位移 | 终点 |
| --- | --- | --- |
| 原提案 | $(1/2,1/2)$ | $p=(5/4,1)$ |
| 转向后 | $(19/44,1/2)$ | $r=(13/11,1)$ |

代入得 $f(r)-f(p)=-2/121$。两点的横向坐标 $2x_1-3x_2$ 分别为 $-7/11$（转向）和 $-1/2$（原提案），所以

$$
f_c(r)-f_c(p)=-\frac{2}{121}+\frac c2\left(\frac{49}{121}-\frac14\right)=\frac{75c-16}{968}.
$$

- $c=1/10$ 时，差为 $-17/1936$，转向后的损失更低。
- $c=1$ 时，差为 $59/968$，转向后的损失更高。两者都是在和原提案比，不是在和起点比。

![两种地形沿已走过的线完全相同，转向相对原提案的收益却相反](assets/two_paths.svg)

**这就是局部观测的盲区。** 任何只使用这段相同观测的确定性规则，都不能保证在这两个候选终点中永远选对。不是所有局部优化都不可能，也不是说更大 batch 没有统计价值；只是在同一参数点增加样本，并不自动得到另一个参数位置的梯度。对应测试 `test_invisible_transverse_curvature_reverses_benefit`。

**如果只许多看一个位置呢？** [宽度札记](width.md)给出二次函数上能从历史恢复的方向、比较两个候选点的充要条件，以及只在两端中点看一次梯度的误差界。额外观测仅用于推导，不是优化器的一部分。

## 6. 接口契约与代价

```python
import torch
from cyclo_adamw import CycloAdamW

p = torch.zeros(2, dtype=torch.float64, requires_grad=True)
opt = CycloAdamW([p], lr=1, eps=1, betas=(0, 0), weight_decay=0,
                 gamma=0, warmup_steps=0, gate="none", response_strength=0.5,
                 track_stats=True)
for _ in range(2):  # 第 4 节的两个观测点，不是训练配置
    opt.zero_grad(set_to_none=True)
    x, y = p
    loss = 4 - 3*x - y + 4*x.square()/3
    loss.backward()
    opt.step(loss=loss, objective_id=0)
print(opt.diagnostics()["response"])  # matched, predicted=2.75, actual=2, damping≈0.13636
```

- **不传 `objective_id` 就没有响应。** ID 为非负 Python 整数。相邻两次使用同一 ID，表示调用者确认两次损失与梯度可比、参数间没有未记录的位移。`opt.step(closure, objective_id=0)` 也可以，闭包仍只调用一次。`response_strength=0` 完全关闭这一层。
- **不要把训练任务编号当成 ID。** 换 batch、随机增强、重新抽 dropout、改变损失权重或模型状态、裁剪梯度、未撤销的缩放、外部改写参数等都可能破坏假设。即使新 batch 仅给第二个损失加常数，$y$ 也不变而 $F$ 会变，足以制造虚假的落差。普通随机训练应省略 ID。分布式场景需调用者保证损失和梯度对应同一个全局目标，代码不跨进程同步。
- 启用时必须给有限原始损失；`gamma=0` 允许带符号目标，否则还要求非负。对**两次**损失加同一常数不改变 $F$，但会影响数值门槛和全局反馈。正比例联合缩放 $L,g,\varepsilon$（固定门控也缩放 $h_{DL}$）时，$P,F,W$ 同比例缩放，$D^{-1}y$ 和投影系数不变；精确算术下轨迹不变。
- `diagnostics()["response"]` 报告 `status`、`predicted`、`actual` 和全局 `damping`。`first` 无历史，`changed` 换 ID，`unreliable` 预测不可靠，`warmup` 只记录，`matched` 可比较。`matched` 不代表一定转向。`track_stats=True` 还记录每个张量实际使用的 `damping`；`effective_lr` 是 $\ell\phi q$，不能概括转向。
- 换 ID 只记新观测；有效步不传 ID 会清除配对历史。仅部分张量缺梯度时，缺席者的梯度历史失效；完全没有梯度时不推进时钟。ID 不会重置 Adam 矩、损失 EMA 或门控历史。
- 额外常驻空间为每个活跃张量一份梯度，另有逐张量临时量、线性复杂度归约及每设备的标量同步。无需额外前向或反向。2.2 检查点会保存配对历史和强度；加载 2.1 检查点则从无配对开始，使用构造时的新选项。恢复后若目标不同，换 ID 或省略它。

## 7. 哪些想法已有先例？

- [Ceres 的信赖域方法](https://ceres-solver.readthedocs.io/latest/nnls_solving.html#trust-region-methods)用实际下降与模型预测比较来管理信赖域。这里用前一步的一阶预测，不拒绝已完成的步，也不搜索半径。
- [Multi-Batch L-BFGS](https://arxiv.org/abs/1605.06049) 讨论不同批次的梯度差不可靠，使用重叠样本构造曲率对。这里不计算重叠梯度，不做拟牛顿矩阵更新，以更严格的同目标契约换取简单性。
- [Adan](https://arxiv.org/abs/2208.06677) 也使用梯度差，但用于估计动量等量。此处仅在 Adam 方向形成后做单侧收缩。以上是定位，不是首创性声明。
