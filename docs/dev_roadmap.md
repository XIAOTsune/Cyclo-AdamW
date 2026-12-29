# Cyclo-AdamW · 开放问题 / Open problems

**当前目标：用最小的例子检验设计。** 你不需要 GPU 或数据集就能参与。先读 [更新规则](algorithm_design.md)，再看 [证明和反例](stationarity.md)。列出的方向都是问题，不是已完成的功能或实验结果。

## 1. 步长上界是否过于保守？ / Sharper step-size conditions

[两点周期反例](stationarity.md) 已说明，当 $\beta_1=0$、$\kappa=1$ 时，两种自适应门控不可能对任意超过 $2\varepsilon/L$ 的恒定步长给出统一保证。非零动量时，驻点证明用 $\sqrt{\hat v_i}+\varepsilon\ge\varepsilon$ 统一控制所有坐标。这抛弃了二阶矩和局部曲率信息，导致允许的步长非常小。能否先在对角二次函数上，给出依赖实际分母或局部曲率的条件？

**从这里开始：** 取一个坐标、无动量、无衰减，直接求出使 $|x_{t+1}|<|x_t|$ 的步长区间，再检查区间能否沿轨迹保持。解释你用的是固定步长还是状态相关步长。

## 2. 什么时候门控会引入方向偏差？ / Selection bias

[三点分布反例](stationarity.md) 说明逐样本对齐不保证总体无偏。能否找出使门控后的条件期望仍为零的对称性条件？当动量或历史作用量与当前样本相关时，推导中哪一步会失效？

**A useful contribution:** state precisely which variables are conditioned on. Give a finite distribution, its probabilities and a reachable optimizer state. Calculate the conditional means both with and without the gate.

## 3. 如何理解衰减项？ / Decoupled decay

在 $\phi q$ 变小时，固定的解耦衰减相对于梯度更新变强。即使 $q=0$，权重仍可能移动。研究 $f(x)=(x-a)^2/2$ 且 $a\ne0$ 时的平衡条件，区分目标的驻点与优化器的固定点。不要把耦合 L2 正则化与解耦衰减混为一谈。

## 4. 门控应当以什么为单位？ / Tensor partitioning

同一个向量拆成两个参数张量，可能改变门控。能否刻画拆分前后更新相同的充分条件？如果提出按层或按参数组聚合的规则，请说明是否需要跨设备归约、如何处理缺失梯度、以及历史状态如何恢复。

## 5. 损失反馈自身能解释什么？ / Isolate loss feedback

目前驻点分析只用到了反馈乘子的上下界，并未利用平方根或 EMA 的具体形式。可以先关闭门控，研究给损失加常数、目标存在不可消除的正下界、或损失短暂回升时，反馈产生的差异。区分相同梯度对应的单步比较与完整轨迹比较。

## 如何提交 / How to contribute

- **推导或反例**：指出相关公式和假设，给出最小例子、逐步计算以及它能支持和不能支持的结论。欢迎用中文或英文提交 Issue 或 PR。
- **代码改动**：先列出修改的更新方程；补充手算能核对的 CPU 测试，说明是否改变默认行为、状态格式或旧检查点的可用性。
- **Proof reviews are valuable on their own.** A counterexample or a corrected inequality is a complete contribution. Training results are not required. See the [verification guide](verification_plan.md).
