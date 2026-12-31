# Cyclo-AdamW · 开放问题 / Open problems

**当前目标：用最小的例子检验设计。** 你不需要 GPU 或数据集就能参与。先读 [更新规则](algorithm_design.md)，再看 [证明和反例](stationarity.md)。列出的方向都是问题，不是已完成的功能或实验结果。

## 1. 步长上界是否过于保守？ / Sharper step-size conditions

[两点周期反例](stationarity.md) 已说明，当 $\beta_1=0$、$\kappa=1$ 时，两种自适应门控不可能对任意超过 $2\varepsilon/L$ 的恒定步长给出统一保证。非零动量时，驻点证明用 $\sqrt{\hat v_i}+\varepsilon\ge\varepsilon$ 统一控制所有坐标。这抛弃了二阶矩和局部曲率信息，导致允许的步长非常小。[离散能量推导](energy.md)给出了一个保留实际分母和方向的单步充分条件。带统一正余量时仍可推出驻点界，但怎样从初始条件保证这份余量沿整条轨迹成立？若只知道局部曲率，又需要怎样修改？

**从这里开始：** 取一个坐标、无动量、无衰减，直接求出使 $|x_{t+1}|<|x_t|$ 的步长区间，再检查区间能否沿轨迹保持。解释你用的是固定步长还是状态相关步长。

## 2. 什么时候门控会引入方向偏差？ / Selection bias

[三点分布反例](stationarity.md) 说明逐样本对齐不保证总体无偏。能否找出使门控后的条件期望仍为零的对称性条件？当动量或历史作用量与当前样本相关时，推导中哪一步会失效？

**A useful contribution:** state precisely which variables are conditioned on. Give a finite distribution, its probabilities and a reachable optimizer state. Calculate the conditional means both with and without the gate.

## 3. 如何理解衰减项？ / Decoupled decay

在 $\phi q$ 变小时，固定的解耦衰减相对于梯度更新变强。即使 $q=0$，权重仍可能移动。研究 $f(x)=(x-a)^2/2$ 且 $a\ne0$ 时的平衡条件，区分目标的驻点与优化器的固定点。不要把耦合 L2 正则化与解耦衰减混为一谈。

## 4. 门控应当以什么为单位？ / Tensor partitioning

同一个向量拆成两个参数张量，既会改变投影的分母，还可能让两个分块对是否迎向变化作出不同判断。先关闭门控比较转向，再加回门控，能否刻画拆分前后更新相同的充分条件？如果提出按层或按参数组聚合的规则，请说明是否需要跨设备归约、如何处理缺失梯度、以及历史状态如何恢复。

## 5. 损失反馈自身能解释什么？ / Isolate loss feedback

目前驻点分析只用到了反馈乘子的上下界，并未利用平方根或 EMA 的具体形式。可以先关闭门控，研究给损失加常数、目标存在不可消除的正下界、或损失短暂回升时，反馈产生的差异。区分相同梯度对应的单步比较与完整轨迹比较。

## 6. 走过的路能提供多少宽度？ / Reusing secants

[宽度札记](width.md)给出了二次函数上比较两个候选终点的充要条件。若只保留最近两条近乎平行的位移，梯度误差会怎样放大？能否用稳定的低秩投影，在不追加前向或反向的情况下，估计看不见的那一块曲率带来的误差？请明确区分全量历史、有限记忆和 2.2 实际存储的状态。

如果允许多看一次，可以比较终点中点的梯度、两端各一次损失与复用旧观测。分别列出计算和存储成本，在 Hessian 变化或梯度有误差时给出判定条件。中点探测是理论参照，**当前没有实现**。

## 7. 越过不同 batch 的界线 / Comparable observations

[方向响应](medium_response.md)要求两次损失和梯度来自同一个目标。换 batch 后，即使模型没动，二者也可能一起变。请先构造一个纯采样造成的虚假阻力，再讨论共享样本、成对差分或置信界能否分开两种变化。重复填写同一个 `objective_id` 不会让这两个观测可比。

## 8. 全局落差该归因给谁？ / Attribution

目前所有张量共享一个下降落差，但各自用梯度差确定收缩方向。先取两个不耦合的二次项，令一个贡献绝大部分预测误差，另一个只有微弱曲率；比较全局和分块阻尼。再加入交叉项，检查是否还能唯一分账。别把总损失没降够直接当作某一层遇到了岩石。

## 9. 不给定初始强度，记忆还值多少？ / Memory without a prescribed norm

[论文工作稿 0.2](../paper/README.md) 的两步定理预先给定初始梯度强度 $r$。若把 $r$ 改成实测范数，选权本身的导数也要计入预算。[严格凸二次反例](hamiltonian_memory.md)中，两种规则的位移相同，只有后者超支。能否构造对所有强度同时可行的规则，或证明不同强度的最优值无法兼得？

再把查询次数增至三次，对所有梯度联合计价。请区分完整历史与压缩状态，并在非共线梯度上核对；只在最坏二次函数上取等，尚不能说明对其他地形也可达界。[两步原型](../examples/two_step_memory.py) · [测试](../tests/test_hamiltonian_memory.py)

## 如何提交 / How to contribute

- **推导或反例**：指出相关公式和假设，给出最小例子、逐步计算以及它能支持和不能支持的结论。欢迎用中文或英文提交 Issue 或 PR。
- **代码改动**：先列出修改的更新方程；补充手算能核对的 CPU 测试，说明是否改变默认行为、状态格式或旧检查点的可用性。
- **Proof reviews are valuable on their own.** A counterexample or a corrected inequality is a complete contribution. Training results are not required. See the [verification guide](verification_plan.md).
