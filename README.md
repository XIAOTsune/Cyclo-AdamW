# Cyclo-AdamW

**AdamW with loss feedback and per-tensor action gates · 带损失反馈和张量门控的 PyTorch 优化器**

[算法与公式 / Algorithm](docs/algorithm_design.md) · [证明与反例 / Theory](docs/stationarity.md) · [实现 / Source](src/cyclo_adamw.py) · [参与研究 / Open questions](docs/dev_roadmap.md) · [引用 / Cite](CITATION.cff)

AdamW 给出了一个候选更新。**如果一个张量里的部分坐标在顺着梯度下降，另一部分却因动量在逆行，这一步该走多远？** Cyclo-AdamW 把这个问题拆成两层：用损失的相对变化调整全局步长，再为每个张量计算一个介于 0 和 1 之间的更新比例。

**Research status · 2.1.0.** A bounded loss ratio adjusts the global step. Each tensor can then attenuate the candidate Adam direction using its current work, its own history and optionally the sign of its predicted decrease. The project contains an installable implementation, algebraic tests, a deterministic stationarity analysis and a stochastic counterexample. **There are no 2.1 training results or claims of faster training or better accuracy.**

## 一步中发生了什么？ / What changes in one step?

令 $d$ 为偏差修正后的 Adam 方向，$g$ 为当前梯度，$\ell$ 为基础学习率。实际更新为

$$
\theta^+=(1-\ell\lambda)\theta-\ell\,\phi\,q\,d.
$$

- **全局反馈** $\phi$：对平滑损失和固定参考值的比值取幂，再裁剪。默认指数为 $1/2$，保留了 [FAN XIANGYANG 的摆线构思](README_ALGO.md)。这是启发式设计，不是求解最速降线问题。
- **张量门控** $q$：比较 $A=\operatorname{mean}(|g_i d_i|)$ 与 $S=\operatorname{mean}(g_i d_i)$。前者衡量大小，后者保留方向。门控只缩放梯度更新，不冻结动量，也不缩放解耦权重衰减。

| `gate` | 热身后的规则 / After warmup |
| --- | --- |
| `none` | $q=1$。只用全局反馈；还可设 `gamma=0` 退化为普通 AdamW 更新。 |
| `fixed` (default) | 固定正阈值下 $q=\min(1,\ell\phi A/h_{DL})$。`h_dl=0` 关闭此门控。 |
| `relative` | $q=A/B$。以自身历史为参照，避免固定阈值让小更新多乘一次学习率。 |
| `aligned` | $q=\max(S,0)/B$。若动量方向与当前梯度整体相反，跳过该张量的梯度更新。 |

Here $B=\max(A,\kappa R_{\rm prev})$, with $R$ an EMA of absolute work $A$. The two adaptive gates use $q=0$ if $B=0$. For example, if $g_i d_i$ is $(4/3,-2/3)$ and $B=1$, `relative` takes a full step while `aligned` takes **one third of both coordinates**. This is not a coordinate mask or a noise detector.

## 安装与使用 / Quick start

Python ≥ 3.9, PyTorch ≥ 2.0. Install from this repository:

```bash
git clone https://github.com/XIAOTsune/Cyclo-AdamW.git
cd Cyclo-AdamW
python -m pip install .
```

在现有训练循环中，直接传入本次反向传播使用的损失。以下选择 `aligned` 且关闭热身，方便观察门控；**不是经实验调优的配置**。

```python
from cyclo_adamw import CycloAdamW

opt = CycloAdamW(model.parameters(), lr=1e-3, gate="aligned", warmup_steps=0)

for inputs, targets in loader:
    opt.zero_grad(set_to_none=True)
    loss = criterion(model(inputs), targets)
    loss.backward()
    opt.step(loss=loss)  # no second forward/backward pass
```

Alternatively, `opt.step(closure)` calls the closure once with gradient tracking enabled. The closure must clear gradients, compute the loss, call `backward()` and return the loss. **Use one API, not both.** With feedback enabled, plain `opt.step()` raises an error instead of silently skipping the update.

| 设置 / Option | 默认值 / Default | 范围与含义 / Semantics |
| --- | --- | --- |
| `lr`, `betas`, `eps`, `weight_decay` | `1e-3`, `(0.9, 0.999)`, `1e-8`, `0.01` | AdamW 参数；衰减始终用基础学习率。 |
| `warmup_steps` | `500` | 前 500 个有效更新按 AdamW 走，不是线性升温。短于或等于 500 步时默认不会启用反馈或门控。 |
| `loss_alpha`, `gamma`, `phi_bounds` | `0.9`, `0.5`, `(0.1, 1.2)` | 损失 EMA、反馈指数、裁剪区间。参考值在热身末步或之后第一次出现正 EMA 时锁定。 |
| `gate`, `h_dl` | `"fixed"`, `1e-8` | 保留固定阈值思路；阈值只用于 `fixed`。 |
| `kappa`, `action_beta` | `1.0`, `0.9` | 历史参照倍数和作用量 EMA 系数。仅用于 `relative` 和 `aligned`。 |
| `track_stats` | `False` | 开启后，`opt.diagnostics()` 还会列出每个参与更新的张量的 $A,S,q$ 和有效学习率。 |

**使用边界 / Practical limits**

- `gamma=0` disables loss feedback and permits `opt.step()` after `backward()`. It **does not** disable gating. Use `gamma=0, gate="none"` for the AdamW reduction. `opt.phi` is the global multiplier before gating.
- Loss must be finite, nonnegative and unscaled when feedback is active. For a signed objective, disable feedback or supply a meaningful nonnegative gap. Adding a constant changes the feedback. In distributed training, ensure all replicas receive the same loss signal; the optimizer does not synchronize it.
- 使用实数、稠密的 FP32/FP64 参数和梯度。`eps` 和 `fixed` 模式的非零 `h_dl` 不得小于 `torch.finfo(dtype).tiny`。调用者负责梯度有限性。启用反馈时读取一次标量损失，可能触发 GPU 同步；读取张量诊断也可能同步。未实现 fused、capturable 或可微优化器路径。
- 各参数组可单独设 AdamW 参数和门控参数。损失反馈、热身和诊断开关全局共享。`state_dict()` 包含损失参考值、时钟和门控历史，不含诊断开关或上次读数。旧版优化器状态不能直接加载；可单独加载模型并新建优化器。

## 值得核查的三个结论 / Three results to check

1. **固定阈值有代价。** 在一维二次函数、无动量、无衰减等特定条件下，固定正阈值使目标值出现 $\Theta(1/t)$ 的尾部；相对和方向一致门控有几何上界。关闭门控也有几何上界。
2. **门值允许为零。** 在全梯度、全局光滑、有下界、无衰减且步长足够小并远离零时，自适应门控仍可推出梯度平方可和。分析不覆盖默认训练配置。步长过大时，即使损失反馈开启，参数也可能在两个非驻点之间反复跳动。
3. **局部方向正确不代表总体无偏。** 一个只有三个可能取值的随机例子中，未门控方向的条件均值恰好为零，门控后却非零。

[逐步推导、假设和反例 / Read the proofs and counterexample](docs/stationarity.md) · [相关工作与算法定义 / Related work](docs/algorithm_design.md)

## 不需要 GPU 也能参与 / Contribute without a GPU

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The [CPU tests](tests/test_optimizer.py) check equations and state transitions using small tensors. No dataset download, training or benchmark is involved. Proof reviews, counterexamples and minimal regression tests are welcome. See the [roadmap](docs/dev_roadmap.md) and [verification guide](docs/verification_plan.md).

[示例脚本](examples/) 与 [ResNet-18 脚本](src/cifar10_compare.py) 不属于单元测试。图像示例需安装 `.[examples]`，运行时可能下载数据并训练。历史版本、[旧报告](docs/verification_report.md) 和 [旧 CIFAR-10 对比](docs/cifar10_resnet18_comparison.md) 仅供追溯，不代表 2.1 的性能；当前唯一安装入口是 `cyclo_adamw.CycloAdamW`。

## 作者、许可与引用 / Credit and license

**FAN XIANGYANG** 提出本项目的物理类比与原始构思。若在研究或衍生工作中使用本项目，请注明原作者、仓库与所用版本。Released under [Apache-2.0](LICENSE); see [NOTICE](NOTICE).

```bibtex
@misc{CycloAdamW2026,
  author = {FAN, XIANGYANG},
  title = {Cyclo-AdamW: A Physics-Inspired Optimizer},
  year = {2026},
  version = {2.1.0},
  howpublished = {GitHub repository},
  url = {https://github.com/XIAOTsune/Cyclo-AdamW}
}
```
