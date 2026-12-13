# 可微算子与伴随推导

```{contents} 本页目录
:depth: 2
:local: true
```

有了第 3 章的通用计算图引擎，框架就只剩一件事情才能“转起来”：为每一个数学原语填写前向计算规则和反向求导规则。`python/needle/ops/` 用三个文件（`ops_mathematic.py`、`ops_logarithmic.py`、`ops_tuple.py`）实现了神经网络所需的全部基础可微算子。读这一层的核心目标不是死记导数公式，而是看懂**张量形状变换与伴随算子的对偶关系**，以及**数值稳定性如何在浮点硬件约束下倒逼算法改写**。

## 算子的前反向双面契约

Needle 中每一个 `Op` 子类都严格遵守一条“上下分层契约”：

- **`compute(self, *args: Tuple[NDArray]) -> NDArray`**：工作在**计算图之下**。传入的 `args` 已经被 `realize_cached_data()` 解包成底层 `NDArray`（或 NumPy 数组），因此这里只管调最快的底层数组原语（如 `a @ b`、`a.permute(axes)`），完全不产生计算图节点。
- **`gradient(self, out_grad: Tensor, node: Tensor) -> Tensor | Tuple[Tensor]`**：工作在**计算图之上**。入参 `out_grad` 是当前输出节点的上游伴随张量 $\bar{v}$，`node` 是前向生成的 `Tensor` 节点（可经 `node.inputs` 取回前向输入张量）。返回值必须由 `Tensor` 算子拼装而成，这样反向图才能自动支持高阶求导，并且与 `LAZY_MODE` 兼容。

<callout emoji="💡">
**避坑提示：切勿在 `gradient` 里混入裸 `NDArray` 或 NumPy 专属 API**（任何修复后建议用第 4.4.3 节的 `gradient_check` 校验）：
- `ReLU.gradient`（`ops_mathematic.py:296-299`）：原代码调用 `.copy()` 与布尔索引 `out[out > 0] = 1`，在 `nd` 后端均不存在并立刻报错。应直接利用 `NDArray.__gt__` 返回的 0/1 掩码：`out = node.realize_cached_data(); return out_grad * Tensor(out > 0, device=out_grad.device, dtype=out_grad.dtype, requires_grad=False)`。
- `Tanh.gradient`（L310–312）：原代码把裸 `NDArray` 混入 `Tensor` 乘法落入 `MulScalar` 崩溃，应纯用 `Tensor` 算子改写为 `out_grad * (1 - node ** 2)`。
</callout>

## 逐元素算子与 MatMul 梯度

逐元素与标量算子的伴随规则直接由一元/二元微积分给出，真正需要小心形状账本的是矩阵乘法 `MatMul`。设前向计算为 $C = A B$，其中 $A \in \mathbb{R}^{m \times n}$、$B \in \mathbb{R}^{n \times p}$、$C \in \mathbb{R}^{m \times p}$，已知标量损失 $L$ 对输出的伴随 $\bar{C} = \frac{\partial L}{\partial C} \in \mathbb{R}^{m \times p}$。按分量展开链式法则：

$$\bar{A}_{ik} = \frac{\partial L}{\partial A_{ik}} = \sum_{j=1}^{p} \frac{\partial L}{\partial C_{ij}} \frac{\partial C_{ij}}{\partial A_{ik}} = \sum_{j=1}^{p} \bar{C}_{ij} B_{kj} = (\bar{C} B^\top)_{ik}$$

$$\bar{B}_{kj} = \frac{\partial L}{\partial B_{kj}} = \sum_{i=1}^{m} \frac{\partial L}{\partial C_{ij}} \frac{\partial C_{ij}}{\partial B_{kj}} = \sum_{i=1}^{m} A_{ik} \bar{C}_{ij} = (A^\top \bar{C})_{kj}$$

检验形状瞬间确认无误：$\bar{C}(m,p) \cdot B^\top(p,n) \to \bar{A}(m,n)$；$A^\top(n,m) \cdot \bar{C}(m,p) \to \bar{B}(n,p)$。注意计算量账本：**前向 1 次 GEMM，反向要做 2 次同规模 GEMM**（对输入求导传给更浅层 + 对权重求导用于参数更新），这就是深度学习“反向传播计算量约为前向 2 倍、单步总计约 3 倍前向 FLOPs”的直接来源。

更进一步，`MatMul.gradient` 保留了高维批量广播的兼容逻辑：假设 $A \in \mathbb{R}^{b_1 \times b_2 \times m \times n}$ 与共享权重 $B \in \mathbb{R}^{n \times p}$ 相乘得到 $C \in \mathbb{R}^{b_1 \times b_2 \times m \times p}$，则 `matmul(transpose(lhs), out_grad)` 产出的 `rgrad` 形状为 $(b_1, b_2, n, p)$。

由于同一个权重矩阵 $B$ 被所有 batch 样本共享（等价于隐式扇出），必须把多余的前缀维度 `(0, 1)` 求和归约回 `rhs.shape`（注：当前仓库中 `NEEDLE_BACKEND="np"` 已在真实模型上不可用，详见第 5.1 节与第 9.2 节）：

```python
class MatMul(TensorOp):
    def compute(self, a, b):
        return a @ b

    def gradient(self, out_grad, node):
        lhs, rhs = node.inputs
        lgrad = matmul(out_grad, transpose(rhs))
        rgrad = matmul(transpose(lhs), out_grad)
        # 若前向发生高维批量广播，将多出的前缀维求和归约回原始输入形状
        if lgrad.shape != lhs.shape:
            lgrad = lgrad.sum(tuple(range(len(lgrad.shape) - len(lhs.shape))))
        if rgrad.shape != rhs.shape:
            rgrad = rgrad.sum(tuple(range(len(rgrad.shape) - len(rhs.shape))))
        return lgrad, rgrad
```

（提示：`MatMul.gradient` 处理了前缀多维广播，但若发生同秩中某维为 1 的广播如 `(1, m, n) @ (B, n, p)`，还需进一步按维比对 `1` 并求和；在当前 `nd` 后端中 `NDArray.__matmul__` 本身限制了仅支持 2D 矩阵，故不存在高维批量广播问题。）下表汇总仓库中全部已实现可微算子的前向定义与反向伴随速查表：

| **算子类名** | **前向计算** $y = f(\cdot)$ | **反向伴随 `gradient(g, node)`** | **备注 / 坑点** |
|-|-|-|-|
| `EWiseAdd` / `AddScalar` | $a + b$ / $a + c$ | $(g, g)$ / $g$ | 直接透传梯度 |
| `EWiseMul` / `MulScalar` | $a \odot b$ / $c \cdot a$ | $(g \odot b, \; g \odot a)$ / $c \cdot g$ | 乘法需缓存前向输入 $a, b$ |
| `EWiseDiv` / `DivScalar` | $a / b$ / $a / c$ | $(g / b, \; -g \odot a \odot b^{-2})$ / $g / c$ | 注意分母为 0 产生 `NaN` |
| `EWisePow` / `PowerScalar` | $a^b$ / $a^c$ | $(g \cdot b a^{b-1}, \; g \cdot a^b \ln a)$ / $g \cdot c a^{c-1}$ | `EWisePow` 需 $a > 0$ |
| `Negate` / `Log` / `Exp` | $-a$ / $\ln a$ / $e^a$ | $-g$ / $g / a$ / $g \odot e^a$ | `Exp` 可复用 `node` 省一次 `exp` |
| `ReLU` / `Tanh` | $\max(a, 0)$ / $\tanh(a)$ | $g \odot \mathbb{I}[y > 0]$ / $g \odot (1 - \tanh^2 a)$ | **两者反向在 `nd` 后端均崩溃**（见 4.1 节） |
| `MatMul` | $A B$ | $(g B^\top, \; A^\top g)$ + 前缀维归约 | 占训练总 FLOPs 的绝大部分 |
| `Transpose` / `Reshape` | 交换两轴 / 重塑形状 | 同轴 `Transpose` / 还原原形状 | 自伴随 / 互逆线性双射 |
| `BroadcastTo` ↔ `Summation` | 沿轴复制 / 沿轴求和 | 沿扩张轴求和 / `reshape` 后广播 | 严格的数学伴随对偶 |
| `Stack` ↔ `Split` | 元组堆叠 / 沿轴拆分 | 同轴 `Split` / 同轴 `Stack` | 连接 `Tensor` 与 `TensorTuple` |
| `LogSumExp` | $\ln \sum e^{z_i}$ | $\mathrm{broadcast}(g) \odot \mathrm{softmax}(z)$ | **`nd` 后端前反向均崩溃**（见 4.4 节） |
| `LogSoftmax` | $z - \mathrm{LogSumExp}(z)$ | 应为 $g - (\sum g) \cdot \mathrm{softmax}(z)$ | **仓库现存 Bug**（见 4.4 节） |

## 形状变换与伴随对偶算子

所有形状变换算子都是不含可学参数的线性映射 $y = M x$，因此它们的反向伴随一定是其线性算子的**转置（伴随算子）** $\bar{x} = M^\top \bar{y}$。抓住这条几何直觉，四组算子的梯度设计瞬间通透：

- **`BroadcastTo` 与 `Summation` 互为伴随对偶**：把一个标量 $a$ 广播成向量 $(a, a, \dots, a)^\top = \mathbf{1}_n \cdot a$，该线性映射的矩阵是列向量 $\mathbf{1}_n$；它的转置就是行向量 $\mathbf{1}_n^\top$，作用在 $\bar{y}$ 上恰好是**沿广播维求和**$\sum_{i=1}^n \bar{y}_i$！反过来，沿某轴求和的矩阵是 $\mathbf{1}_n^\top$，其转置是 $\mathbf{1}_n$，作用在标量梯度上恰好是把梯度**复制广播回原始维度**。
- **代码实现里的维度对齐细节**：看 `BroadcastTo.gradient`（`ops_mathematic.py:186-195`），从右向左对齐 `ori_shape` 与 `now_shape`，找出所有新增的前导维以及原始长度为 1 但被扩张的维度，收集到 `to_sequese` 元组后调用 `out_grad.sum(tuple(to_sequese)).reshape(ori_shape)`。而 `Summation.gradient`（L210–225）则先把被约掉的轴在 `shape` 里重置为 `1`，再 `broadcast_to(reshape(out_grad, shape), a.shape)`。
- **`Transpose` 与 `Reshape`**：`Transpose` 仅交换指定的两根轴（默认最后两轴），置换矩阵是正交对称矩阵 $P^\top = P$，故反向仍是相同 `axes` 的 `transpose(out_grad, self.axes)`；`Reshape` 在元素顺序上只是恒等映射，反向只需 `reshape(out_grad, node.inputs[0].shape)` 恢复元信息。
- **`Stack` 与 `Split`**：`stack([t_0, ..., t_{k-1}], axis)` 接受经 `make_tuple` 打包后的 `TensorTuple`，沿新轴拼成高一维 `Tensor`；其反向伴随正是把 `out_grad` 沿同一轴 `split` 回长度为 $k$ 的 `TensorTuple`，反过来 `Split.gradient` 则是把梯度元组 `stack` 回单个 `Tensor`。

**对比：NumPy 隐式广播三大规则 vs. Needle 显式 `broadcast_to`**。习惯了 NumPy/PyTorch 的开发者常在 Needle 里踩广播坑，根源在于两者的契约截然不同。NumPy 允许任意二元运算触发隐式广播，遵循三条严格规则：

1. **右对齐维度（Right-align dimensions）**：将两个张量的 `shape` 从最右侧（尾维）对齐；
2. **前导补 1（Pad leading 1s）**：秩更低的张量自动在左侧补足长度为 `1` 的维度，直至两者秩相等（例如 `(D,)` 自动视作 `(1, D)`）；
3. **沿 1 维扩张（Expand size-1 axes）**：逐维比对，若两维相等或其中一维为 `1` 则兼容扩张，否则抛出形状不匹配异常。

相反，Needle 的 `NDArray.broadcast_to` **完全不做规则 1 与规则 2**——它要求输入与目标必须**同秩（equal-rank）**，只执行规则 3（将长度为 `1` 的轴步长置 `0`）。仓库中 `BatchNorm1d` 与 `LayerNorm1d` 直接对 1D `(D,)` 调用 `.broadcast_to((B, D))` 而漏写前置 `.reshape((1, D))`，正是踩中了这一契约差异（越界根因与静默损坏视图剖析详见第 5.2 节与第 7.4 节）。

## 数值稳定：LogSumExp 与梯度检验

### LogSumExp 与 max-shift

分类任务的交叉熵损失离不开 $\text{LogSumExp}(z) = \ln \sum_{j=1}^C e^{z_j}$。在数学纸面上它极其温和，但在 IEEE 754 **`float32`** 硬件上却是一个随时爆炸的雷区。

**算一笔 float32 溢出账**：单精度浮点数的最大有限值约为 $3.40 \times 10^{38}$，而 $\ln(3.40 \times 10^{38}) \approx 88.72$。假设某次前向推理得到的 logits 向量是 $z = [100.0, \; 101.0, \; 99.0]$（这在训练初期或无归一化的大权重下非常常见）：

- **朴素公式直接算**：$e^{100.0} = \text{inf}$，求和得 $\text{inf}$，取对数仍得 $\text{inf}$；再计算 `log_sum - z_y` 或反向里的 $e^{z_i} / \sum e^{z_j} = \text{inf} / \text{inf} = \text{NaN}$，整个训练瞬间崩溃！
- **Max-Shift 恒等变换**：令 $m = \max_j z_j = 101.0$，把 $e^m$ 提出对数之外，即 $\text{LogSumExp}(z) = m + \ln \sum_{j=1}^{C} e^{z_j - m}$。代入手算：$z - m = [-1.0, \; 0.0, \; -2.0]$，所有指数项严格落在 $(0, 1]$ 区间内（彻底消灭上溢，且最大值项 $e^0 = 1$ 保证了求和至少为 1，彻底消灭下溢至 0 导致的 $\ln 0 = -\infty$），于是 $101.0 + \ln(e^{-1} + e^0 + e^{-2}) = 101.0 + \ln(1.5032) \approx 101.4076$。

对照 `python/needle/ops/ops_logarithmic.py`（L31–56），`LogSumExp` 在公式层面采用了上述 max-shift 稳定前反向，但源码在默认 `nd` 后端下潜伏着三处 NumPy 遗留假设，直接运行会崩溃：

- `compute`**缺少显式广播（L39）**：`Z - max_z_original` 未调 `.broadcast_to(Z.shape)`，触发 `NDArray.__sub__` 同形断言失败。
- `axes is None`**丢失 `keepdims`（L37）**：`NDArray.reduce_view_out`（`ndarray.py:578-581`）在 `axis is None` 时忽略 `keepdims=True` 并返回 `(1,)`。
- `gradient`**混入裸 `NDArray`（L47）**：`exp(z - max_z)` 用 `Tensor` 直接减去裸 `NDArray`，应包装为 `Tensor(max_z.broadcast_to(z.shape), device=z.device, dtype=z.dtype, requires_grad=False)`；此外 `axes=(-1,)` 还会同步触发第 5.4.2 节的负轴规约 Bug。

```python
class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        tmp = LogSumExp(axes=(len(Z.shape) - 1,)).compute(Z).reshape((Z.shape[0], 1))
        return Z - tmp  # nd 后端下还需 tmp.broadcast_to(Z.shape)

    # TODO: not correct yet  <--- 仓库作者留下的未修复标记！
    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        z = node.inputs[0]
        axes = (-1,)
        max_z = z.realize_cached_data().max(axes, keepdims=True)
        exp_z = exp(z - max_z)
        sum_exp_z = summation(exp_z, axes).reshape((z.shape[0], 1))
        # BUG: 这里漏了对 out_grad 沿最后一维求和！
        return out_grad - out_grad * (exp_z / sum_exp_z.broadcast_to(z.shape))

class LogSumExp(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        max_z_original = Z.max(self.axes, keepdims=True)  # axes=None 时 nd 忽略 keepdims
        max_z_reduce = Z.max(self.axes, keepdims=False)
        # BUG(nd): Z - max_z_original 缺少 .broadcast_to(Z.shape)
        return (
            array_api.log(array_api.sum(array_api.exp(Z - max_z_original), self.axes))
            + max_z_reduce
        )

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        z = node.inputs[0]
        max_z = z.realize_cached_data().max(self.axes, keepdims=True)
        exp_z = exp(z - max_z)  # BUG(nd): Tensor 减去裸 NDArray 触发类型崩溃
        sum_exp_z = summation(exp_z, self.axes)
        grad_sum_exp_z = out_grad / sum_exp_z
        expand_shape = list(z.shape)
        axes = range(len(expand_shape)) if self.axes is None else self.axes
        for axis in axes:
            expand_shape[axis] = 1
        grad_exp_z = grad_sum_exp_z.reshape(expand_shape).broadcast_to(z.shape)
        return grad_exp_z * exp_z
```

### LogSoftmax 梯度缺陷诊断

设单行向量 $y_i = \text{LogSoftmax}(z)_i = z_i - \ln \sum_k e^{z_k}$，令 $p_j = \text{softmax}(z)_j = \frac{e^{z_j}}{\sum_k e^{z_k}}$。求全雅可比矩阵元素 $\frac{\partial y_i}{\partial z_j} = \delta_{ij} - p_j$（注意第二项依赖列下标 $j$ 而与行下标 $i$ 无关）。现在套用 VJP 对 $i$ 求和：

$$\bar{z}_j = \sum_{i=1}^{C} \bar{y}_i \frac{\partial y_i}{\partial z_j} = \sum_{i=1}^{C} \bar{y}_i (\delta_{ij} - p_j) = \bar{y}_j - \left(\sum_{i=1}^{C} \bar{y}_i\right) \cdot p_j$$

对照仓库第 24 行 `out_grad - out_grad * softmax(z)`：它把标量因子 $\sum_i \bar{y}_i$ 错写成了逐元素向量 $\bar{y}_j$！代入极简反例 $z = [0, 0]$（$p = [0.5, 0.5]$）、$\bar{y} = [1, 0]$：正确梯度为 $[1, 0] - (1+0)\cdot[0.5, 0.5] = [0.5, -0.5]$（分量和恒为 0，满足平移不变性 $\text{LogSoftmax}(z + c) = \text{LogSoftmax}(z)$），而原代码算出 $[0.5, 0]$。

修复方式很直接：将乘号前的 `out_grad` 替换为 `summation(out_grad, axes=(-1,)).reshape((z.shape[0], 1)).broadcast_to(z.shape)`。

### 数值梯度检验 gradient_check

写完任意算子的 `gradient()` 后，最可靠的验证手段是用中心有限差分 $\frac{f(x+\epsilon e_i) - f(x-\epsilon e_i)}{2\epsilon}$ 与解析梯度逐元素比对：

```python
import numpy as np

def gradient_check(f, *args, eps=1e-4, tol=1e-3):
    """用中心有限差分验证任意可微算子/函数的解析梯度（返回最大绝对误差）。"""
    out = f(*args)
    out.backward()
    analytic_grads = [a.grad.numpy().copy() for a in args]
    max_err = 0.0
    for idx, a in enumerate(args):
        orig = a.numpy().copy()
        num_grad = np.zeros_like(orig, dtype=np.float32)
        for pos in np.ndindex(orig.shape):
            p_plus, p_minus = orig.copy(), orig.copy()
            p_plus[pos] += eps
            p_minus[pos] -= eps
            a.data = type(a)(p_plus, device=a.device, dtype=a.dtype, requires_grad=False)
            y_plus = f(*args).numpy().sum()
            a.data = type(a)(p_minus, device=a.device, dtype=a.dtype, requires_grad=False)
            y_minus = f(*args).numpy().sum()
            num_grad[pos] = (y_plus - y_minus) / (2 * eps)
        a.data = type(a)(orig, device=a.device, dtype=a.dtype, requires_grad=False)
        max_err = max(max_err, float(np.max(np.abs(analytic_grads[idx] - num_grad))))
    assert max_err < tol, f"Gradient check failed: max_err={max_err:.6f} >= {tol}"
    return max_err
```

**为什么 `float32` 下步长应选** $\epsilon \approx 10^{-3}\text{–}10^{-4}$ **而非越小越好？**中心差分的泰勒截断误差为 $O(\epsilon^2)$，而浮点相减 $f(x+\epsilon) - f(x-\epsilon)$ 除以 $2\epsilon$ 产生的**灾难性抵消（Catastrophic Cancellation）**舍入误差为 $O(\epsilon_{\mathrm{mach}} / \epsilon)$。两者之和在 $\epsilon^* \sim \epsilon_{\mathrm{mach}}^{1/3}$ 处最优：对 `float32`（$\epsilon_{\mathrm{mach}} \approx 1.19 \times 10^{-7}$），$\epsilon^* \approx 4.9 \times 10^{-3}$；若盲目取 $10^{-7}$，分子有效位被相减抵消，误差反而剧增。

把上述 `gradient_check` 跑在 `f = lambda z: (ops.logsoftmax(z) * w).sum()`（取 `z = [[0.0, 0.0]], w = [[1.0, 0.0]]`）上，解析梯度得 `[0.5, 0.0]` 而数值梯度为 `[0.5, -0.5]`，脚本会以 `max_err=0.500000 >= 0.001` 精准抓出缺陷。

## 多输出元组与常量折叠

并非所有算子都只产出单个张量：`Split` 把一个张量拆成 $k$ 个切片，`LSTM` 同时输出隐藏态与细胞态，算子融合（如 `FusedAddScalars`）也可能一次吐出多个结果。`ops_tuple.py` 用三个简洁原语打通了多输出自动微分：

- **`MakeTensorTuple`**：将多个 `Tensor` 打包为 `TensorTuple`；反向时入参 `out_grad` 也是 `TensorTuple`，拆包返回 `tuple(out_grad[i] for i in range(len(out_grad)))`。
- **`TupleGetItem(index)`**：从 `TensorTuple` 提取第 `index` 项。反向构造一个同长度的梯度元组——第 `index` 位填入 `out_grad`，其余位置全部填 `init.zeros_like(value)`。
- **图优化雏形——常量折叠（Constant Folding）**：看 `TupleGetItem.__call__`（L21–26）：当 `fold_const=True` 且输入 `a` 正是由 `MakeTensorTuple` 产生时，直接短路返回 `a.inputs[self.index]`，省去了冗余的打包/拆包图节点对。
- **`FusedAddScalars(c0, c1)`**：演示多输出融合算子的伴随汇聚——前向一次返回 `(a + c0, a + c1)`，反向把两个输出分支的梯度直接相加 `out_grad[0] + out_grad[1]` 传回单一输入 `a`。

## 卷积算子桩与转置卷积推导

仓库 `ops_mathematic.py`（L361–435）保留了 HW4 卷积相关的四个算子桩（当前抛出 `NotImplementedError`）。为什么实现二维卷积 `Conv` 必须先实现 `Flip`、`Dilate` 和 `UnDilate` 这三个看似冷门的算子？答案全在**卷积的伴随推导**里：

- **前向 `Conv(X, W, stride=s, padding=p)`**：采用 **NHWC** 布局（输入 $(N, H, W, C_{\text{in}})$，卷积核 $(K, K, C_{\text{in}}, C_{\text{out}})$）。经典实现通过 `X.pad(...)` 补零后，用 `NDArray.as_strided` 零拷贝构造 6D 滑动窗口视图 `(N, H_out, W_out, K, K, C_in)`（即 **im2col**），`compact().reshape(...)` 后一次 2D `MatMul` 即完成全部空间位置的通道乘加。
- **对输入** $X$ **的伴随** $\bar{X}$：步长为 $s$ 的下采样卷积，其转置算子等价于先对上游梯度 `out_grad` 在空间两维做 **`Dilate(dilation=s-1)`**（每两个像素间插 $s-1$ 行/列零），再把卷积核 $W$ 沿空间两维做 **`Flip(axes=(0, 1))`**（旋转 180°）并交换输入/输出通道，最后用 `padding = K - 1 - p` 再调用一次普通 `Conv`！
- **对卷积核** $W$ **的伴随** $\bar{W}$：同样先对 `out_grad` 做 `Dilate(s-1)`，再将输入 $X$ 的 `(N, C_in)` 与 `out_grad` 的 `(N, C_out)` 转置为“批维变通道维、通道维变批维”后复用一次 `Conv`！
- **`Dilate` ↔ `UnDilate` 互为伴随对偶**，`Flip` 是自伴随对偶（翻转两次还原）——因此只要实现这 4 个原语，卷积不仅能算一阶梯度，连二阶梯度也能全部自动闭合。

**数值手算 1：`im2col` 的 6D `as_strided` 步长推导**。设补零后的输入 `X_pad` 形状为 $(N, H_p, W_p, C_{\mathrm{in}})$，紧凑步长为 $(N_s, H_s, W_s, C_s)$；使用尺寸 $K \times K$、步长 $s$ 的卷积核，输出空间尺寸为 $H_{\mathrm{out}} = \lfloor (H_p - K)/s \rfloor + 1$（$W_{\mathrm{out}}$ 同理）。输出像素 $(n, h_o, w_o)$ 对应的感受野窗口内偏移 $(k_h, k_w, c)$ 落在 `X_pad` 的坐标 $(n, \; h_o \cdot s + k_h, \; w_o \cdot s + k_w, \; c)$，展开物理地址得：

$$\mathrm{idx} = n \cdot N_s + h_o \cdot (H_s \cdot s) + w_o \cdot (W_s \cdot s) + k_h \cdot H_s + k_w \cdot W_s + c \cdot C_s$$

提取六个系数即可零拷贝构造 6D 滑动窗口视图：形状 `(N, H_out, W_out, K, K, C_in)`、步长 `(Ns, Hs*s, Ws*s, Hs, Ws, Cs)`。代入具体数值 $N=1, H=4, W=4, C_{\mathrm{in}}=2, K=3, s=1, p=1$：补零后 `X_pad` 形状 `(1, 6, 6, 2)`、步长 `(72, 12, 2, 1)` → 6D 视图形状 `(1, 4, 4, 3, 3, 2)`、步长 `(72, 12, 2, 12, 2, 1)` → 调用 `compact().reshape((16, 18))` 与 `W.reshape((18, C_out))` 做一次 2D `MatMul`，再 `reshape((1, 4, 4, C_out))` 即完成全图二维卷积！

**数值手算 2：1D 转置卷积反向传播为什么等于 `Dilate(s-1)` + `Flip(W)` + `padding = K-1-p`？**取 1D 输入 $x = [x_0, x_1, x_2, x_3, x_4]$（长 5）、卷积核 $w = [w_0, w_1, w_2]$（$K=3$）、步长 $s=2$、填充 $p=0$。前向产出 2 个输出：$y_0 = w_0 x_0 + w_1 x_1 + w_2 x_2$，$y_1 = w_0 x_2 + w_1 x_3 + w_2 x_4$；由链式法则直接得精确梯度 $\bar{x} = [w_0\bar{y}_0, \; w_1\bar{y}_0, \; w_2\bar{y}_0 + w_0\bar{y}_1, \; w_1\bar{y}_1, \; w_2\bar{y}_1]$。按伴随配方只需四步：

1. 对 $\bar{y} = [\bar{y}_0, \bar{y}_1]$ 做 `Dilate(s-1=1)`，得到 $[\bar{y}_0, 0, \bar{y}_1]$；
2. 两端补零 `padding = K - 1 - p = 2`，得到 $[0, 0, \bar{y}_0, 0, \bar{y}_1, 0, 0]$；
3. 翻转卷积核 `Flip(w)`，得到 $[w_2, w_1, w_0]$；
4. 步长 1 滑动点积 5 个位置，结果恰好是 $[w_0\bar{y}_0, \; w_1\bar{y}_0, \; w_2\bar{y}_0 + w_0\bar{y}_1, \; w_1\bar{y}_1, \; w_2\bar{y}_1]$——五项与解析链式法则分毫不差。

## 小结

- 所有 `Op` 严守双面契约：`compute` 运行在裸 `NDArray` 之上不建图，`gradient` 必须完全由高层 `TensorOp` 拼装以保高阶可微与后端无关性。
- 形状算子本质上是线性映射，伴随即为转置：`BroadcastTo ↔ Summation`、`Stack ↔ Split` 互为对偶，`Transpose`/`Flip` 自伴随；务必牢记 Needle `broadcast_to` 要求同秩，不执行 NumPy 的前导补 1。
- `LogSumExp` 靠 max-shift 抵御 `float32` 指数上溢（$e^{88.72}$），而任意算子反向公式都可用 `float32` 步长 $10^{-3}\text{–}10^{-4}$ 的中心差分 `gradient_check` 自动抓虫。
- 仓库 `ops/` 存在四处高优先级 `nd` 后端缺陷（`ReLU.gradient`、`Tanh.gradient`、`LogSumExp` 前反向与 `LogSoftmax.gradient` 漏求和），修完即可完整解锁 `nd` 后端训练。
