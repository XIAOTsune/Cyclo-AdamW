# 2.1 核对指南 / Verification without training

[README](../README.md) · [算法定义](algorithm_design.md) · [分析与反例](stationarity.md) · [CPU tests](../tests/test_optimizer.py)

## 1. 检查公式与实现是否一致

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

默认只收集 `tests/`。不需要下载训练数据，也不根据精度或速度判断通过与否。下表的 `-k` 值可以传给 `python -m pytest -q -k <关键词>`。

| 检查点 / Invariant | `-k` | 应观察到的行为 |
| --- | --- | --- |
| AdamW 退化路径 | `adamw_warmup` | 热身或同时关闭两种调节时，小梯度下的参数和矩也与 PyTorch 参考实现一致。 |
| 损失参考 | `reference` | 先平滑后锁定，参考为零时等待；极端比例被裁剪。 |
| 阈值与衰减 | `fixed_gate` | 固定门控使用反馈后的步长，衰减只用基础学习率。 |
| 历史时序 | `previous_action` | 首次门控读热身历史，不提前纳入当前样本。 |
| 方向抵消 | `alignment` | 门值是一个张量共享的标量，而非逐坐标掩码。 |
| 联合缩放 | `rescaling` | 对自适应门控，同时缩放损失、梯度和 `eps`，参数更新不变。 |
| 两点周期 | `two_cycle` | 核对恒定损失下 $1\to -1\to 1$ 的两个更新；反馈与门控均放行全步。 |
| 随机反例 | `conditional_bias` | 穷举三种取值；不做采样，核对条件平均方向。 |
| 时钟与恢复 | `clocks or roundtrip` | 缺失梯度不推进张量时钟；恢复前后后续更新一致。 |
| 接口与错误 | `closure or invalid or sparse` | 闭包只调用一次；输入校验失败不应留下部分更新。 |

这些测试只能发现特定实现错误，不能证明算法收敛。反之，精确算术推导也不能替代检查点、浮点数或接口测试。

## 2. 复核理论 / Proof review checklist

1. 标明所用时钟：全局有效更新 $t$，还是特定张量有梯度的次数 $k$？驻点证明中二者恰好相同。
2. 区分候选方向、门控后的位移和包含权重衰减的完整位移。检查是否偷用了 $q>0$ 或把 $B$ 当成 Hessian 上界。
3. 先在有限前缀 $1,\ldots,T$ 上求和，再检查每个常数是否与 $T$ 无关。特别注意 $R_1=A_1$，不是 $(1-\rho)A_1$。
4. Check the quantifiers. A best-iterate gradient bound is not a last-iterate rate. A conditional one-step bias is not a divergence theorem. For new claims, include a boundary case where an assumption fails.

## 3. 如何理解历史数据 / Reading the archive

以下只是对已有文件的索引，**不是 2.1 的基准结果**。两个不同路径的旧版 CIFAR-10 日志不可互换：

| 旧文件 | AdamW 最后 / 最高测试准确率 | Cyclo-AdamW v2 最后 / 最高测试准确率 |
| --- | --- | --- |
| [根目录](../comparison_results.json) | 92.58% / 92.71% | 92.37% / 92.62% |
| [src 目录](../src/comparison_results.json) | 91.71% / 92.61% | 92.20% / 92.45% |

两个文件的末轮排序相反。旧 [对比脚本](https://github.com/XIAOTsune/Cyclo-AdamW/blob/2fe5992a7fa541aede4857741e2f0bb87c9c7097/src/cifar10_compare.py) 的 Cyclo 分支在已有梯度后又通过闭包执行一次前向和反向，可能影响 BatchNorm 统计量和时间。不能据此推断优化器本身的速度差异。旧 [Rosenbrock 报告](verification_report.md) 中的 3.3123 属于缺少偏差修正的 V1，不是此版本的结果。

[当前示例](../examples/) 和 [ResNet-18 脚本](../src/cifar10_compare.py) 与单元测试分离。如未来有人独立进行比较，应提供版本、环境、全部种子、相同初始状态和数据顺序、每步前向/反向次数、同等调参预算，以及预先选定的统计指标。至少区分 AdamW、仅反馈、仅门控和两者同时启用，避免按最佳单次结果归因。
