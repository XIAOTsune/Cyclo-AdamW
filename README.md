# Cyclo-AdamW

**Cyclo-AdamW 2.2.0 · 带损失反馈、张量门控与可选转向的 PyTorch 优化器**

> **理论工作稿 0.2 · 从单步变分原理到损失自适应动力学**　[PDF（13 页）](paper/Cyclo-working-draft-0.2.pdf) · [正文](paper/manuscript.md) · [推导账本](docs/hamiltonian_memory.md) · [两步原型](examples/two_step_memory.py)
>
> 在相同的两次查询和灵敏度预算下，什么时候保留旧梯度能改善最坏终点损失？工作稿版本独立于软件版本。

[创作故事：如果是光，它会怎么走？](docs/origin_story.md) · [视频口播与分镜](docs/video_script.md) · [介质响应推导](docs/medium_response.md)

一支钻头碰到斜岩层时，慢一点，还是换个方向？如果它看不见前方，只知道脚下和身后的坡度，能不能做出这个判断？

Cyclo-AdamW 从 AdamW 给的方向出发。先用损失反馈决定整体步长，再让每个张量决定走几成。2.2 增加了可选的**转向**：比较上一步预计和实际的下降量，用两次梯度之差判断下一步该收回哪个方向的分量。它要先走过一步才能作出反应，不知道前方的地形。

**Research status.** An opt-in, one-step-delayed correction can change the Adam direction before tensor-wise gating. We give a deterministic stationarity bound and an example where indistinguishable histories favor opposite decisions. **No 2.2 training results or claims of faster training or higher accuracy.**

[算法 / Algorithm](docs/algorithm_design.md) · [证明 / Theory](docs/stationarity.md) · [实现 / Source](src/cyclo_adamw.py) · [参与研究 / Open questions](docs/dev_roadmap.md) · [引用 / Cite](CITATION.cff)

## 一步中发生了什么？ / What changes in one step?

令 $d$ 为偏差修正后的 Adam 方向，$g$ 为当前梯度，$\ell$ 为基础学习率。实际更新为

$$
\theta^+=(1-\ell\lambda)\theta-\ell\,\phi\,q\,z.
$$

- **全局反馈** $\phi$：对平滑损失和固定参考值的比值取幂，再裁剪。默认指数为 $1/2$，保留了 [FAN XIANGYANG 的摆线构思](README_ALGO.md)。这是启发式设计，不是求解最速降线问题。
- **方向响应** $z$：默认 $z=d$。只有明确配对同一确定性目标的相邻观测时，才可能沿梯度变化方向做单侧收缩，保留 Adam 度量下的切向分量。详见[投影公式与手算](docs/medium_response.md)。
- **张量门控** $q$：比较 $A=\operatorname{mean}(|g_i z_i|)$ 与 $S=\operatorname{mean}(g_i z_i)$。前者衡量大小，后者保留方向。门控只缩放梯度更新，不冻结动量，也不缩放解耦权重衰减。

| `gate` | 热身后的规则 / After warmup |
| --- | --- |
| `none` | $q=1$。关闭门控，反馈和方向响应仍可独立启用。 |
| `fixed` (default) | 固定正阈值下 $q=\min(1,\ell\phi A/h_{DL})$。`h_dl=0` 关闭此门控。 |
| `relative` | $q=A/B$。以自身历史为参照，避免固定阈值让小更新多乘一次学习率。 |
| `aligned` | $q=\max(S,0)/B$。若修正后方向 $z$ 与当前梯度的内积非正，跳过该张量的梯度更新。 |

Here $B=\max(A,\kappa R_{\rm prev})$, with $R$ an EMA of absolute work $A$. The two adaptive gates use $q=0$ if $B=0$. For example, if $g_i z_i$ is $(4/3,-2/3)$ and $B=1$, `relative` takes a full step while `aligned` takes **one third of both coordinates**. This is not a coordinate mask or a noise detector.

## 这一次转弯值不值？ / The blind spot

在下面两块地形上，沿白线看到的损失和梯度处处相同。第一步预计下降 2.75，实际下降 2；下一步的候选位移从 $(1/2,1/2)$ 变成 $(19/44,1/2)$。同一次修正，左边比原提案好，右边却更差。

![白线上的观测完全相同，转向相对原提案的收益却相反](docs/assets/two_paths.svg)

[两个严格凸二次函数的推导](docs/medium_response.md) · [对应的代数测试](tests/test_response.py) · [若只许多看一个位置，选哪里？](docs/width.md)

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

### 什么时候才传 `objective_id`？ / Opting in

**普通随机小批次请沿用上面的写法，不传 ID。** 在[确定性手算示例](docs/medium_response.md)里，连续两次 `opt.step(loss=loss, objective_id=0)` 表示调用者确认两次损失和梯度来自同一个目标，且中间没有外部参数改动。`0` 只是一个非负整数标签。换数据、随机增强、重新抽 dropout、改变损失权重或裁剪梯度时，不要沿用同一 ID。优化器无法替你检查这些条件。

首次只记录；热身后若上一步的预测下降可靠、实测下降更小，才考虑转向。更换 ID 会重新配对，省略 ID 的有效更新会清除配对历史。`response_strength=0` 完全关闭这一层。启用后可用 `opt.diagnostics()["response"]` 查看配对状态、预测下降、实际下降和阻尼上限。

| 设置 / Option | 默认值 / Default | 范围与含义 / Semantics |
| --- | --- | --- |
| `lr`, `betas`, `eps`, `weight_decay` | `1e-3`, `(0.9, 0.999)`, `1e-8`, `0.01` | AdamW 参数；衰减始终用基础学习率。 |
| `warmup_steps` | `500` | 前 500 个有效更新按 AdamW 走，不是线性升温。短于或等于 500 步时默认只记录历史，不调节步长或方向。 |
| `loss_alpha`, `gamma`, `phi_bounds` | `0.9`, `0.5`, `(0.1, 1.2)` | 损失 EMA、反馈指数、裁剪区间。参考值在热身末步或之后第一次出现正 EMA 时锁定。 |
| `gate`, `h_dl` | `"fixed"`, `1e-8` | 保留固定阈值思路；阈值只用于 `fixed`。 |
| `kappa`, `action_beta` | `1.0`, `0.9` | 历史参照倍数和作用量 EMA 系数。仅用于 `relative` 和 `aligned`。 |
| `response_strength` | `0.5` | 方向修正上限，范围 $[0,1)$。**不传 ID 不启用**。 |
| `track_stats` | `False` | 开启后，`opt.diagnostics()` 还会列出每个参与更新的张量的 $A,S,q$ 和有效学习率，以及观测时实际使用的阻尼。 |

**使用边界 / Practical limits**

- `gamma=0` disables global feedback only. With directional observations active, a finite unscaled loss is still required (signed values allowed). Use `gamma=0, gate="none"` without an ID for the AdamW reduction and plain `opt.step()`. `opt.phi` is the global multiplier before gating.
- Loss must be finite, nonnegative and unscaled when feedback is active. For a signed objective, disable feedback or supply a meaningful nonnegative gap. Adding a constant changes the feedback. In distributed training, ensure all replicas receive the same loss signal; the optimizer does not synchronize it.
- 使用实数、稠密的 FP32/FP64 参数和梯度。`eps` 和 `fixed` 模式的非零 `h_dl` 不得小于 `torch.finfo(dtype).tiny`。调用者负责梯度有限性。启用反馈时读取标量损失，读取诊断时也可能触发 GPU 同步。方向观测另需每个活跃张量一份梯度历史、临时空间和归约同步，不增加前向或反向次数。未实现 fused、capturable 或可微优化器路径。
- 各参数组可单独设 AdamW 参数和门控参数。损失反馈、热身、方向响应强度和诊断开关全局共享。`state_dict()` 含损失参考值、时钟、门控及配对历史，不含诊断开关或上次读数。2.1 检查点可加载，从无配对开始；更早版本请单独加载模型并新建优化器。

## 值得核查的四个结论 / Four results to check

1. **固定阈值有代价。** 在一维二次函数、无动量、无衰减、关闭方向响应等特定条件下，固定正阈值使目标值出现 $\Theta(1/t)$ 的尾部；相对和方向一致门控有几何上界。关闭门控也有几何上界。
2. **门值允许为零。** 在全梯度、全局光滑、有下界、无衰减且步长足够小并远离零时，无论是否启用有界方向响应，自适应门控仍可推出梯度平方可和。分析不覆盖默认训练配置。步长过大时，即使损失反馈开启，参数也可能在两个非驻点之间反复跳动。
3. **Loss 可以回升，总账却在下降。** 在上述小步长条件下，目标差加上动量滞后的平方乘以 $1/(2\beta_1 L)$（$\beta_1>0$）逐步不增。一个[手算例子](docs/energy.md)里，参数恰好到达谷底，下一步又被惯性带了出去。这个界还限制了所有损失回升的总量，不代表优化器知道什么时候值得上坡。
4. **局部方向正确不代表总体无偏。** 一个只有三个可能取值的随机例子中，未门控方向的条件均值恰好为零，门控后却非零。

[逐步推导、假设和反例 / Read the proofs and counterexample](docs/stationarity.md) · [相关工作与算法定义 / Related work](docs/algorithm_design.md)

## 为什么是平方根？为什么要记住上一步？ / Theory draft 0.2

**下面是独立的理论研究，尚未改写 2.2.0。** 我们想知道：不先指定平方根反馈或指数动量，只规定优化器要争取什么、能看到什么、要为哪些误差付出代价，会推导出什么更新？

### 一步：既要走得远，也要对输入变化稳定

冻结度规 $D$，把梯度估计 $m$ 写成白化坐标 $x=D^{-1/2}m$，实际位移为 $-D^{-1/2}Y(x)$。让位移长度和响应对信号的局部灵敏度共用一笔预算：

$$
\|Y(x)\|^2+\sigma^2\|J(x)\|_{\rm op}^2\le R(U)^2,\qquad
R(U)^2=\frac{2\rho(U+U_0)}{L}.
$$

这里 $J$ 是响应对输入的雅可比，$\sigma>0$ 是扰动尺度，$L$ 是白化后的光滑常数。$U=f-f_{\rm low}$ 是相对给定下界的损失差，$U_0$ 是固定容差，$\rho$ 控制允许的泰勒余项。

在二维及以上，若要求同一个连续可微响应在**每种信号强度**下都最大化最坏方向的预测下降，唯一解是

$$
Y(x)=R(U)\frac{x}{\sqrt{\sigma^2+\|x\|^2}}.
$$

两个平方根有不同来源：步幅上限随 $\sqrt{U+U_0}$ 变化，是因为允许的余项随损失差线性增加；强信号下步幅趋于饱和，是因为输入灵敏度也占预算。若改问**真实下降**，梯度估计失准时，最优决定可能是停步。[变分推导](docs/hamiltonian_response.md) · [预测与真实下降的差距](paper/figures/decision-gap.svg) · [另加指数记忆后的耗散条件](docs/hamiltonian_clock.md)

### 两步：记住旧梯度，还是混合两次梯度？

对同一个有下界的光滑目标做两次精确查询，比较两步后**最坏的终点损失差**，越小越好。第二步都能读到新损失；对新旧梯度的灵敏度用同一块雅可比计价。以 $U=9/2$、初始梯度强度 $r=3$、$L=1$、$\sigma=4$、$U_0=0$、$\rho=1/4$ 为例，三种规则第一步都走 $0.9$：

| 第二步允许读的梯度 | 达界组合的系数比（旧 : 新） | 最坏终点损失差 | 脚本对应行 |
| --- | ---: | ---: | --- |
| 只读新梯度 | 0 : 1 | 1.2991501454 | `fresh` |
| 只读旧梯度，仍计其灵敏度 | 1 : 0 | 1.0804500000 | `old` |
| 两次梯度都可读 | 10 : 7 | 0.9674179263 | `joint` |

这个例子里，**保留旧梯度有收益，混合两次梯度还有额外收益**。联合预算下，一组达界系数正比于 $r$ 和首步二次模型预报的第二次梯度强度 $\ell$，并非固定的指数平均。

若改为两次输入各有一份扰动预算，且只读旧梯度尚未到达最坏二次函数的最低值，混合严格更好当且仅当归一化扰动交叉矩上界 $\chi<\ell/r$。本例门槛是 $0.7$；$\chi$ 不是两次梯度的余弦。

脚本中的 `replay` 得到更小的 $0.55125$，但它**不计旧梯度的灵敏度**，不能放进上表比较。这种规则还可能在真梯度非零时永久停步。

**适用范围。** 两步结论限定在二维及以上、固定度规、确定性正交等变的策略中。求导时固定标量读数，初始强度 $r$ 预先给定，且 $0<\rho\le27/32$。直接改用实测范数选权，位移可以完全相同，灵敏度却可能超出预算。两步结果不证明长期收敛或神经网络训练加速。

在仓库根目录复现，无需数据集：

```bash
python -m pip install -e ".[test]"
python examples/two_step_memory.py
python -m pytest -q -rs tests/test_hamiltonian_memory.py
```

[论文 §6 / Paper](paper/manuscript.md) · [两步证明、量纲和反例](docs/hamiltonian_memory.md) · [PyTorch 原型](examples/two_step_memory.py) · [代数与自动微分核验](tests/test_hamiltonian_memory.py) · [研究主账本](docs/hamiltonian_refraction.md)

## 不需要 GPU 也能参与 / Contribute without a GPU

```bash
python -m pip install -e ".[test]"
python -m pytest -q -rs
```

The [optimizer tests](tests/test_optimizer.py), [directional checks](tests/test_response.py), [energy checks](tests/test_energy.py) and [width identities](tests/test_width.py) use small tensors and explicit algebraic examples. No dataset download, training or benchmark is involved. Proof reviews, counterexamples and minimal regression tests are welcome. See the [roadmap](docs/dev_roadmap.md) and [verification guide](docs/verification_plan.md).

[图像训练示例](examples/) 与 [ResNet-18 脚本](src/cifar10_compare.py) 不属于单元测试。图像示例需安装 `.[examples]`，运行时可能下载数据并训练。历史版本、[旧报告](docs/verification_report.md) 和 [旧 CIFAR-10 对比](docs/cifar10_resnet18_comparison.md) 仅供追溯，不代表 2.2 的性能；当前唯一安装入口是 `cyclo_adamw.CycloAdamW`。

## 作者、许可与引用 / Credit and license

**FAN XIANGYANG** 提出本项目的物理类比与原始构思。若在研究或衍生工作中使用本项目，请注明原作者、仓库与所用版本。Released under [Apache-2.0](LICENSE); see [NOTICE](NOTICE).

```bibtex
@misc{CycloAdamW2026,
  author = {FAN, XIANGYANG},
  title = {Cyclo-AdamW: A Physics-Inspired Optimizer},
  year = {2026},
  version = {2.2.0},
  howpublished = {GitHub repository},
  url = {https://github.com/XIAOTsune/Cyclo-AdamW}
}
```
