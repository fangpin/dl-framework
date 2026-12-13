# 神经网络、初始化与优化器

```{contents} 本页目录
:depth: 2
:local: true
```

有了自动微分、算子库与高速后端，理论上你已经可以像 `apps/simple_ml.py` 那样手动维护 `W1, W2` 两个裸 `Tensor` 来训练神经网络了。但一旦网络从两层 MLP 扩展到几十层残差块或 Transformer，手写参数列表、训练/推理模式切换和动量状态字典很快就会失控。第 7 章拆解框架如何把零散张量封装成可组合的 `nn.Module`、方差守恒的初始化器 `init/` 以及一阶优化器 `optim.py`。

## Module 与参数自动发现

`python/needle/nn/nn_basic.py` 解决“模型如何自动收集所有可学权重”的方法堪称极简主义典范：定义一个空壳子类 `class Parameter(Tensor): pass` 作为类型标记（Marker Type），用来区分“需要优化器更新的可学参数”（如 `Linear.weight`）与“不需要优化器更新的普通状态张量”（如 `BatchNorm1d.running_mean`）。

随后，`Module.parameters()` 与 `Module._children()` 不需要像 PyTorch 那样拦截 `__setattr__` 维护 `_parameters` / `_modules` 两个独立有序字典，而是直接递归反射遍历 Python 对象的 `self.__dict__`（支持嵌套 `Module`、`dict`、`list` 与 `tuple`）：

```python
class Parameter(Tensor):
    """A special kind of tensor that represents parameters."""

def _unpack_params(value: object) -> List[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []

class Module:
    def __init__(self):
        self.training = True
    def parameters(self) -> List[Tensor]:
        return _unpack_params(self.__dict__)
    def eval(self):
        self.training = False
        for m in self._children():
            m.training = False
    def train(self):
        self.training = True
        for m in self._children():
            m.training = True
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

**对比 PyTorch 的注册机制**：Needle 的反射方案仅 30 行代码，且天然支持把子模块直接放进普通 Python `list`/`tuple`（例如 `Sequential` 无需发明 `nn.ModuleList`），但存在两处明确局限：

- **权重共享无去重**：缺少 `memo` 去重集合，同一 `Parameter` 挂在两处会被优化器每步重复更新两次。
- **缺少 buffer 与持久化契约**：没有 `register_buffer` 与 `state_dict()`，非参数状态（如 `running_mean`）无法随 `model.to(device)` 自动迁移设备或按名保存。

## Xavier 与 Kaiming 初始化

把所有权重初始化为 0 会导致对称性破缺失败（所有神经元学到完全相同的梯度）；如果随机初始化的方差过大或过小，经过 $L$ 层连乘后，信号方差会以 $c^L$ 指数爆炸或消失。`python/needle/init/init_initializers.py` 实现了两种最经典的方差守恒初始化方案。

**第一性原理推导**：考察单层无偏置线性变换 $y_j = \sum_{i=1}^{n_{\text{in}}} x_i W_{ij}$。假设输入各维独立同分布、均值 0、方差 $\text{Var}(x)$，权重独立同分布、均值 0、方差 $\text{Var}(W)$，且 $x$ 与 $W$ 相互独立，则输出的方差为：

$$\text{Var}(y_j) = \sum_{i=1}^{n_{\text{in}}} \text{Var}(x_i)\text{Var}(W_{ij}) = n_{\text{in}} \cdot \text{Var}(W) \cdot \text{Var}(x)$$

- **Xavier（Glorot）初始化**：针对 `tanh` / 线性激活，要让前向激活方差不变需 $\text{Var}(W) = 1/n_{\text{in}}$，要让反向梯度方差不变需 $\text{Var}(W) = 1/n_{\text{out}}$。取两者调和平均得到 $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$。对于均匀分布 $U(-a, a)$，其方差为 $a^2 / 3$，反解得 $a = \text{gain} \cdot \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}$。
- **Kaiming（He）初始化**：引入 **ReLU** 后，第 $l$ 层的输入是上一层零均值对称预激活经截断后的结果 $x_l = \max(0, y_{l-1})$——注意此时 $\mathbb{E}[x_l] \neq 0$，不能再直接套用零均值方差乘积，而必须改用二阶矩 $\mathbb{E}[x_l^2]$！因权重 $W_l$ 零均值且与 $x_l$ 独立，有 $\mathrm{Var}(y_l) = n_{\mathrm{in}} \mathrm{Var}(W_l) \mathbb{E}[x_l^2]$；再由 $y_{l-1}$ 关于 0 对称分布，ReLU 截掉负半轴恰好使二阶矩折半 $\mathbb{E}[x_l^2] = \frac{1}{2}\mathrm{Var}(y_{l-1})$，从而严格得到 $\mathrm{Var}(y_l) = \frac{1}{2} n_{\mathrm{in}} \mathrm{Var}(W_l) \mathrm{Var}(y_{l-1})$。为保持方差守恒 $\mathrm{Var}(y_l) = \mathrm{Var}(y_{l-1})$，需要增益 $\mathrm{gain} = \sqrt{2}$，令 $\mathrm{Var}(W_l) = \frac{2}{n_{\mathrm{in}}}$；对应均匀分布界为 $\mathrm{bound} = \sqrt{2} \cdot \sqrt{\frac{3}{n_{\mathrm{in}}}} = \sqrt{\frac{6}{n_{\mathrm{in}}}}$。

| **函数（`init_initializers.py`）** | **分布参数** | **适用激活** | **仓库实现细节** |
|-|-|-|-|
| `xavier_uniform` | $U(-a, a), \; a = g\sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}}$ | Sigmoid / Tanh / 线性 | 默认 `gain=1.0` |
| `xavier_normal` | $\mathcal{N}(0, \sigma^2), \; \sigma = g\sqrt{\frac{2}{n_{\text{in}}+n_{\text{out}}}}$ | Sigmoid / Tanh / 线性 | 默认 `gain=1.0` |
| `kaiming_uniform` | $U(-b, b), \; b = \sqrt{2}\sqrt{\frac{3}{n_{\text{in}}}}$ | ReLU（`Linear` 默认） | `gain` 硬编码为 $\sqrt{2}$（未按 `nonlinearity` 参数分支） |
| `kaiming_normal` | $\mathcal{N}(0, \sigma^2), \; \sigma = \sqrt{\frac{2}{n_{\text{in}}}}$ | ReLU 残差网络 | 同上，仅支持 fan_in 模式 |

## 核心层：Linear 与 Dropout

`python/needle/nn/nn_basic.py`（235 行）用极其紧凑的代码搭出了完整的 MLP/ResNet 积木箱，每个层里都藏着与框架底层相呼应的设计细节：

- **`Linear`（L84–114）**：与 PyTorch 将权重存成 `(out_features, in_features)` 再在每次前向做 `X @ W.T` 不同，Needle 直接将 `self.weight` 存为 **`(in_features, out_features)`**，省去每次前向的转置与 `compact` 拷贝！注意偏置初始化的巧妙写法：`init.kaiming_uniform(out_features, 1, ...).transpose()`——把 `out_features` 当作 `fan_in` 传入，再转置为 `(1, out_features)`；前向计算时因为 Needle 不做隐式广播，必须显式写 `ret + self.bias.broadcast_to(ret.shape)`。
- **`SoftmaxLoss`（L146–151）**：交叉熵公式 $\mathcal{L} = \frac{1}{B} \sum_{i=1}^{B} \left(\text{LogSumExp}(z^{(i)}) - z^{(i)}_{y_i}\right)$ 直接由 `ops.logsumexp` 与 `init.one_hot` 组合而成，彻底避免了显式求 `softmax` 再取 `log` 的下溢风险。（细节注意：L148 `init.one_hot(logits.shape[-1], y)` 未透传 `device=logits.device, dtype=logits.dtype`，若在 CUDA 设备训练会引发跨设备张量混算。）
- **`Residual`（L229–235）**：前向仅一行 `return self.fn(x) + x`。从自动微分视角看，它在计算图上为 `x` 制造了一个**扇出为 2** 的分叉点；反向传播时，上游梯度 $\bar{y}$ 会沿着恒等支路无衰减地直接加上主干支路的梯度 $\bar{x} = \bar{y} \cdot (I + \frac{\partial \text{fn}(x)}{\partial x})$，这正是深层网络克服梯度消失的“梯度高速路”。
- **`Dropout`（L217–226）与 Inverted Dropout 原理**：如果训练时随机以概率 $p$ 将神经元置零、测试时不置零，那么测试时的期望激活值会比训练时放大 $\frac{1}{1-p}$ 倍。Needle 采用主流的 **Inverted Dropout**：训练时在采样伯努利掩码 `mask = init.randb(*x.shape, p=1 - self.p)` 后直接除以 $1 - p$，使训练期激活期望 $\mathbb{E}[x \cdot \text{mask} / (1-p)] = x$ 与推理期严格一致，从而在 `eval()` 阶段实现零开销透传。

<callout emoji="💡">
**`nn_basic.py` 两处真实兼容性坑点**（均已收入第 9.2 节清单）：
- `Dropout.forward`（L224）：调用 `init.randb(*x.shape, p=1 - self.p)` 而未传 `dtype`，命中 `init_basic.py:43` 的默认 `dtype="bool"`，在 `nd` 后端（仅支持 `float32`）立刻触发 `AssertionError`；须显式传入 `dtype=x.dtype, device=x.device`。
- `nn_basic.py:9`：遗留了无效导入 `from python.needle.ops.ops_logarithmic import LogSumExp`，在 `PYTHONPATH=python` 下报 `ModuleNotFoundError`，应直接删除。
</callout>

## BatchNorm 与 LayerNorm

### 核心对比与 .data 断图

`BatchNorm1d`（L154–189）与 `LayerNorm1d`（L192–214）虽然共享“减均值、除标准差、仿射缩放平移”的公式骨架 $\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \; y = \gamma \odot \hat{x} + \beta$，但它们在统计维度、状态持久化和图内存行为上截然不同：

| **对比维度** | **`BatchNorm1d`（沿 Batch 轴 `0` 归一化）** | **`LayerNorm1d`（沿 Feature 轴 `-1` 归一化）** |
|-|-|-|
| 均值/方差形状（输入 `(B, D)`） | `(D,)` —— 跨全部 `B` 个样本统计每个特征通道 | `(B, 1)` —— 每个样本独立跨全部 `D` 个特征统计 |
| 训练/推理行为 | **强依赖 `self.training`**：训练用当前批统计量并 EMA 更新 `running_mean/var`；推理用缓存统计量 | **完全一致**：无滑动统计状态，单样本（`B=1`）推理与变长序列（LLM）天然友好 |
| 方差估计细节 | 仓库训练与 EMA 均用有偏方差（除以 $B$）；注：PyTorch 在更新 `running_var` 时使用无偏方差（除以 $B-1$） | 统一使用有偏方差（除以 $D$），与 PyTorch 一致 |
| 仓库源码真实缺陷 | `running_mean/var` 未传 `device/dtype`；1D `(D,)` 直接 `.broadcast_to((B, D))` 缺 `.reshape((1, D))`（L168, 177–188） | 权重名拼为复数 **`self.weights`**、未传 `device/dtype`；`weights/bias` 同样漏 `.reshape((1, D))`（L212–214），且 `axes=(-1,)` 踩负轴 Bug |

**最关键的 Autograd 教训：为什么 `BatchNorm1d` 更新 `running_mean` 时必须写 `batch_mean.data`？**看 `nn_basic.py` 第 171–176 行：

```python
batch_mean = x.sum((0,)) / x.shape[0]
batch_var = ((x - batch_mean.broadcast_to(x.shape)) ** 2).sum((0,)) / x.shape[0]
# 关键：必须取 .data 断图！否则 running_mean 会把第 1..t 步的所有计算图全部串成一条永不释放的链表！
self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean.data
self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var.data
```

设想如果去掉 `.data`：`batch_mean` 挂在当前 step 的计算图上，第 1 步结束后 `self.running_mean` 就会锁住整张图；第 2 步更新又串起旧图与新图——1000 个 step 后内存将堆满 1000 份历史激活，`TENSOR_COUNTER` 线性暴涨直至 OOM。加上 `.data`（调用 `detach()`）后，由于 `self.running_mean` 本身 `requires_grad=False`，Eager 模式下的 `Tensor.make_from_op` 会立刻脱图返回干净常量。

**`nd` 后端跨秩广播 Bug**（L168, L177–188, L212–214）：`BatchNorm1d` 与 `LayerNorm1d` 中 1D 形状 `(D,)` 的均值、方差与仿射参数全部直接调用了 `.broadcast_to(x.shape)`。受限于第 4.3 与 5.2 节剖析的同秩契约（以及 `NDArray.broadcast_to` 漏检秩相等的隐蔽坑），当 `B != D` 时立刻断言崩溃，`B == D` 时更会静默产出损坏视图。修复只需在所有 1D 广播前统一补上 `.reshape((1, self.dim))`（详见第 9.2 节 #10）。

### 从 LayerNorm 到 RMSNorm

跳出单机小模型，看归一化层在大规模分布式与现代 LLM 中的演进脉络：

- **BatchNorm 的跨样本梯度耦合**：由于 $\mu_B, \sigma_B^2$ 跨越同一批次所有样本计算，单条样本的输出与梯度强依赖于同批其余 $B-1$ 条样本。在目标检测/语义分割等大分辨率小批场景（$B=2\text{–}4$）下，批统计量噪声剧增导致精度断崖下降；在多卡数据并行（DDP）训练中，各卡独立算统计量会偏离全局分布，必须引入跨卡 AllReduce 同步的 **SyncBatchNorm**。
- **从 `LayerNorm1d` 桥接到现代 LLM 的 RMSNorm**：正因为 `LayerNorm` 每个 token 独立沿特征维归一化、彻底消灭了跨样本与变长序列耦合，它成为原始 Transformer 的标配；而在 LLaMA、Qwen、DeepSeek 等现代大语言模型中（可与同系列文档《Build LLM from Scratch》互参），LayerNorm 进一步演进为 **RMSNorm**（Zhang & Sennrich, 2019）——直接省去“减均值”中心化步骤，只保留均方根缩放 $y = \gamma \odot \frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon}}$。实证表明重缩放不变性才是稳定训练的主因，去掉均值计算不仅效果持平，还省去一次整行归约与减法访存，在 GPU 融合算子中带来可观提速。

## SGD、Adam 与权重衰减

`python/needle/optim.py`（仅 81 行）实现了 `Optimizer` 基类、`SGD` 与 `Adam`（注：`SGD.clip_grad_norm` 为未实现的 HW4 桩）。两者都采用**耦合 L2 权重衰减（Coupled Weight Decay）**，即先把正则项梯度 $\lambda \theta_{t-1}$ 加进原始梯度 $g_t = \nabla_\theta \mathcal{L} + \lambda \theta_{t-1}$，再送入动量与自适应缩放公式：

- **`SGD`（阻尼动量形式）**：更新规则为 $u_t = \beta u_{t-1} + (1 - \beta) g_t, \quad \theta_t = \theta_{t-1} - \eta u_t$。注意这里带了 $(1 - \beta)$ 阻尼系数（即对梯度做指数移动平均，等价于 PyTorch 的 `dampening = momentum`），使得动量状态 $u_t$ 的幅值量级与原始梯度保持一致，不会像无阻尼 Polyak 动量那样放大 $\frac{1}{1-\beta}$ 倍。
- **`Adam`（自适应一/二阶矩估计 + 偏差修正）**：维护一阶与二阶矩 $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$、$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$，做偏差修正 $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$、$\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$，再更新 $\theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$。**为什么训练初期必须做偏差修正？**因为 $m_0 = 0, \; v_0 = 0$ 且默认 $\beta_2 = 0.999$——在第 1 步（$t=1$）时，不修正的 $v_1 = 0.001 g_1^2$ 被人为缩小了 1000 倍！如果直接用 $v_1$ 做分母，前期步长会产生严重偏差。展开递推式 $m_t = (1-\beta_1)\sum_{i=1}^t \beta_1^{t-i} g_i$，假设各步梯度期望平稳 $\mathbb{E}[g_i] = \mu$，则几何级数求和恰好给出 $\mathbb{E}[m_t] = \mu (1 - \beta_1^t)$；除以 $1 - \beta_1^t$ 就能严格消除零初始化带来的冷启动偏置，而随着 $t \to \infty$，修正因子 $1 - \beta^t \to 1$ 自然淡出。

```python
class Adam(Optimizer):
    def step(self):
        self.t += 1
        for p in self.params:
            if self.weight_decay > 0:
                grad = p.grad.data + self.weight_decay * p.data
            else:
                grad = p.grad.data
            self.m[p] = self.beta1 * self.m[p] + (1 - self.beta1) * grad
            self.v[p] = self.beta2 * self.v[p] + (1 - self.beta2) * (grad**2)
            unbiased_m = self.m[p] / (1 - self.beta1**self.t)
            unbiased_v = self.v[p] / (1 - self.beta2**self.t)
            p.data = p.data - ndl.Tensor(
                self.lr * unbiased_m / (unbiased_v**0.5 + self.eps),
                dtype=p.dtype,
            )
```

**耦合 L2 vs. 解耦权重衰减（AdamW）**：在 SGD 中把 $\lambda \theta$ 加进梯度等价于直接对参数做 $(1 - \eta\lambda)$ 衰减；但在 Adam 中，$\lambda \theta$ 塞入 $g_t$ 后会被二阶矩 $\sqrt{\hat{v}_t}$ 缩放，导致历史梯度大的参数正则化偏弱、小的偏强——这正是 Loshchilov & Hutter（2019）提出 **AdamW** 解耦为 $\theta_t \leftarrow (1 - \eta\lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$ 的根本原因。

**`optim.py` 更新细节审计**（L35, L78–81）：源码写着 `p.data = p.data - ndl.Tensor(self.lr * unbiased_m / ..., dtype=p.dtype)`，未向 `ndl.Tensor(...)` 显式传入 `requires_grad=False` 与 `device=p.device`——虽因 `@data.setter` 只抽取 `cached_data` 未造成跨步图泄漏，但多建了无谓节点且在 CUDA 上有设备回退隐患。更干净的写法是全程基于脱图的 `p.data` 运算：`p.data = p.data - update.data`。

## 卷积与序列模块桩契约

仓库还完整保留了 HW4 卷积与序列建模的模块接口骨架（目前全部 `raise NotImplementedError()`），下表梳理了它们的张量布局契约与实现关键点，便于你在第 9 章动手补齐：

| **模块（文件）** | **输入 / 输出张量布局** | **可学参数形状** | **核心实现要点** |
|-|-|-|-|
| `nn.Conv`（`nn_conv.py`） | 输入输出均为 **NCHW**，内部转 NHWC 调 `ops.conv` | `weight: (K, K, C_in, C_out)`；`bias: (C_out,)` | `padding = K // 2`（same padding）；权重 Kaiming 均匀初始化（fan_in = $K^2 C_{\text{in}}$） |
| `RNNCell` / `RNN`（`nn_sequence.py`） | `X: (T, B, D)`，`h0: (L, B, H)` → `out: (T, B, H), h_n` | `W_ih: (D, H)`, `W_hh: (H, H)`，均匀 $U(-\frac{1}{\sqrt{H}}, \frac{1}{\sqrt{H}})$ | `ops.split(X, axis=0)` 按时间步展开，循环调 Cell 后 `ops.stack` 拼回 |
| `LSTMCell` / `LSTM`（`nn_sequence.py`） | 输入同 RNN，隐态为二元组 `(h, c)` | 合并四门权重 `W_ih: (D, 4H)`, `W_hh: (H, 4H)` | 一次 GEMM 算出 `(i, f, g, o)` 四门拼接结果，切分后用 `Sigmoid`/`Tanh` 更新细胞态 |
| `Embedding`（`nn_sequence.py`） | `x: (T, B)` → `(T, B, E)` | `weight: (V, E)`，$\mathcal{N}(0, 1)$ | 借助 `init.one_hot(V, x)` 转成 `(T*B, V)` 后与 `weight` 做一次 `MatMul` |

## 小结

- `nn_basic.py` 通过空壳子类 `Parameter` 与 `self.__dict__` 反射仅用 30 行实现参数与子模块发现，轻量但不支持权重共享去重、`register_buffer` 与 `state_dict`。
- Xavier 与 Kaiming 初始化均源自层间方差守恒；Kaiming 对 ReLU 的严格推导依赖二阶矩 $\mathbb{E}[x_l^2] = \frac{1}{2}\mathrm{Var}(y_{l-1})$，从而引入 $\sqrt{2}$ 增益。
- `BatchNorm1d` 必须用 `.data` 阻断 `running_mean/var` 跨步图泄漏，且在 `nd` 后端需补齐 `.reshape((1, D))` 修复跨秩广播与 `Dropout` 的 `dtype=x.dtype` 冲突；从 `LayerNorm1d` 去掉均值中心化即自然过渡到现代 LLM 的 **RMSNorm**。
- `SGD` 采用阻尼动量，`Adam` 靠 $1-\beta^t$ 消除冷启动零偏置；两者均采用耦合 L2，而生产 LLM 普遍使用解耦权重衰减的 **AdamW**。
