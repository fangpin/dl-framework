# 动态计算图与自动微分

```{contents} 本页目录
:depth: 2
:local: true
```

有了理论底座，现在正式切入整个框架的心脏——`python/needle/autograd.py`（全文仅 431 行）。这一章拆解 Needle 如何用极简的面向对象层次表达动态计算图，如何在 Eager 与 Lazy 模式之间切换，以及 `compute_gradient_of_variables` 如何一步步完成反向传播。

## 计算图核心类层次

计算图只有两类基本实体：**边（算子 `Op`）**与**节点（数值 `Value`）**。`autograd.py` 严格沿着这条二分法划分了六大核心类：

| **类名（行号）** | **继承关系** | **核心字段 / 契约方法** | **职责与边界** |
|-|-|-|-|
| `Op`（L25–76） | 抽象基类 | `__call__`、`compute(*args)`、`gradient(out_grad, node)`、`gradient_as_tuple` | 定义前向（底层数组）与反向（高层图节点）双面契约；`gradient_as_tuple` 统一将单返回值包装为 1 元组 |
| `TensorOp`（L79–83） | 继承 `Op` | `__call__(*args) -> Tensor.make_from_op(self, args)` | 绝大多数单输出算子的基类（加减乘除、`MatMul`、`LogSumExp` 等） |
| `TensorTupleOp`（L86–90） | 继承 `Op` | `__call__(*args) -> TensorTuple.make_from_op(self, args)` | 多输出算子基类（`MakeTensorTuple`、`Split`、`FusedAddScalars`），返回张量元组节点 |
| `Value`（L93–161） | 节点基类 | `op`、`inputs`、`cached_data`、`requires_grad`；`realize_cached_data()`、`is_leaf()` | 维护 DAG 有向边（指向父节点 `inputs` 与生成算子 `op`）、惰性求值缓存与全局 `TENSOR_COUNTER` 计数 |
| `TensorTuple`（L164–193） | 继承 `Value` | `__len__`、`__getitem__`（返回 `tuple_get_item`）、`__add__`、`detach()` | 表示不支持嵌套的张量元组；通过 `__add__` 支持多输出节点上的扇出梯度累加 |
| `Tensor`（L196–365） | 继承 `Value` | `grad`、`data`（读写属性）、`detach()`、`backward()`、全部运算符重载 | 用户直接交互的张量对象；把 Python 算术表达式（如 `a * b + c`）透明翻译成 `TensorOp` 图构建调用 |

**面向对象细节**：`Value.make_const` 与 `Tensor.make_from_op` 并不调用 `Tensor.__init__`，而是直接通过 `Tensor.__new__(Tensor)` 分配裸实例后再调 `tensor._init(...)`。这样把“用户从外部列表/NumPy 构造叶节点（需走昂贵的 `_array_from_numpy`）”与“算子派生图内中间节点（直接持有上游引用或底层 `NDArray`）”两条路径彻底隔离，避免无谓拷贝。

## Eager 与 Lazy 执行模式

现代深度学习框架在执行策略上分为两大流派：**静态图/惰性执行（Lazy，如早期 TensorFlow 1.x、Tinygrad、XLA）**与**动态图/即时执行（Eager，如 PyTorch 默认模式）**。Needle 在仅 25 行代码内同时支持了这两种模式，核心开关是全局布尔变量 `LAZY_MODE = False`（`autograd.py:12`）：

```python
class Value:
    def realize_cached_data(self):
        """Run compute to realize the cached data"""
        if self.cached_data is not None:
            return self.cached_data
        # 递归触发所有未求值上游节点的 compute，结果缓存在 self.cached_data
        self.cached_data = self.op.compute(
            *[x.realize_cached_data() for x in self.inputs]
        )
        return self.cached_data

    def _init(self, op, inputs, *, num_outputs=1, cached_data=None, requires_grad=None):
        global TENSOR_COUNTER
        TENSOR_COUNTER += 1
        if requires_grad is None:
            requires_grad = any(x.requires_grad for x in inputs)
        self.op = op
        self.inputs = inputs
        self.num_outputs = num_outputs
        self.cached_data = cached_data
        self.requires_grad = requires_grad

class Tensor(Value):
    @staticmethod
    def make_from_op(op: Op, inputs: List["Value"]):
        tensor = Tensor.__new__(Tensor)
        tensor._init(op, inputs)
        if not LAZY_MODE:
            if not tensor.requires_grad:
                return tensor.detach()   # 无需梯度时立即脱图，不保留历史引用
            tensor.realize_cached_data() # Eager 模式：立即计算底层 NDArray
        return tensor
```

这段代码揭示了四个核心工程机制：

1. **`requires_grad` 的传染规则**：`any(x.requires_grad for x in inputs)`——只要输入中有一个需要求导，输出就必须留在计算图里；反之，如果所有输入都不需要求导（例如纯推理阶段的 `eval` 路径），在 Eager 模式下 `if not tensor.requires_grad: return tensor.detach()` 会先调用 `realize_cached_data()` 算出值，再包成一个 `op=None, inputs=[]` 的孤立常量节点返回，从而立刻释放上游引用，防止推理时显存泄漏。
2. **Eager vs. Lazy 的实际差别**：默认 `LAZY_MODE = False` 时，每调用一次算子立刻触发底层 `op.compute()`，便于 Python 断点调试与即时查看 `.shape`；若设为 `True`，`make_from_op` 只在内存中拼接 DAG 节点（`cached_data=None`），直到用户调用 `.numpy()`、`.shape`、`.realize_cached_data()` 或 `.backward()` 时，才递归自顶向下触发求值并记忆化缓存。
3. **`TENSOR_COUNTER` 内存泄漏探针**：`_init` 中 `TENSOR_COUNTER += 1`、`__del__` 中 `TENSOR_COUNTER -= 1`。在 CMU 10-714 测试套件里，它用来检测训练循环结束或引用释放后是否存在残留的计算图循环引用（例如忘了用 `.data` 断图导致所有历史步的 `Tensor` 全部驻留内存）。
4. **`cached_data` 的记忆化防重算**：如果一个节点有多个下游扇出，在 Lazy 模式下递归求值可能多次访问它；开头的 `if self.cached_data is not None: return self.cached_data` 保证每个节点的 `op.compute` 至多执行一次。

## 反向传播核心实现

当用户对标量损失调用 `loss.backward()` 时，`Tensor.backward`（L293–299）会先补齐默认起始梯度 `init.ones(*self.shape, dtype=self.dtype, device=self.device)`（代表 $\frac{\partial L}{\partial L} = 1$；若对非标量张量无参调用 `y.backward()`，语义上等价于对 $\sum y$ 求导），然后把控制权交给 `compute_gradient_of_variables`：

```python
def compute_gradient_of_variables(output_tensor, out_grad):
    # 每个节点 -> 从所有下游收集到的偏伴随列表
    node_to_output_grads_list: Dict[Tensor, List[Tensor]] = {}
    node_to_output_grads_list[output_tensor] = [out_grad]

    # 关键：沿逆拓扑序遍历，保证访问任意节点时其全部下游已处理完毕
    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))

    for tenser in reverse_topo_order:
        tensor_grad = sum_node_list(node_to_output_grads_list[tenser])
        tenser.grad = tensor_grad
        if tenser.op is None:          # 叶节点无上游，停止传播
            continue
        inputs_out_grads = tenser.op.gradient_as_tuple(tensor_grad, tenser)
        for input, out_grad in zip(tenser.inputs, inputs_out_grads):
            if input not in node_to_output_grads_list:
                node_to_output_grads_list[input] = []
            node_to_output_grads_list[input].append(out_grad)

def find_topo_sort(node_list: List[Value]) -> List[Value]:
    visited = set()
    order = []
    for node in node_list:
        topo_sort_dfs(node, visited, order)
    return order

def topo_sort_dfs(node, visited, topo_order):
    """Post-order DFS"""
    if node not in visited:
        visited.add(node)
        for n in node.inputs:          # 先递归访问所有前驱（输入）
            topo_sort_dfs(n, visited, topo_order)
        topo_order.append(node)        # 后序压栈：前驱一定排在当前节点之前
```

**为什么后序 DFS 刚好给出拓扑序？**在计算图中，我们是从输出节点 `output_tensor` 沿着 `node.inputs` **逆向**往输入（叶节点）遍历的。后序遍历保证：对于任意边 $u \to v$（即 $u \in v.\text{inputs}$），递归调用 `topo_sort_dfs(u)` 必然先于 `topo_order.append(v)` 返回，因此 $u$ 一定出现在 `topo_order` 中 $v$ 的前面。把它 `reversed(...)` 之后，所有下游节点 $v$ 一定排在所有上游节点 $u$ 的前面——这恰好满足反向传播的“先汇合全部下游伴随，再向上传播”的依赖顺序。

下面用一个具体的扇出计算图 $L = v_5 = x \cdot w + x^2$（代入 $x = 2.0, \; w = 3.0$）完整手算一遍前向建图、后序 DFS 与逆拓扑传播的每一步状态变迁：

![飞书画板](../assets/images/whiteboard-9781c92065c6d530.svg)

手算核对每一步状态（注意 Python 字典键基于 `Value` 对象身份 `id` 哈希）：

1. **前向构图**：$v_1 = x = 2.0$（Leaf），$v_2 = w = 3.0$（Leaf），$v_3 = \text{EWiseMul}(v_1, v_2) = 6.0$，$v_4 = \text{PowerScalar}(2)(v_1) = 4.0$，$v_5 = \text{EWiseAdd}(v_3, v_4) = 10.0$。
2. **后序 DFS 拓扑序**：从 $v_5$ 出发先探 `inputs[0]=v3`（探 $v_1$ 入列、探 $v_2$ 入列、$v_3$ 入列），再探 `inputs[1]=v4`（$v_1$ 已在 `visited` 中跳过、$v_4$ 入列），最后 $v_5$ 入列。得到 `topo_order = [v1, v2, v3, v4, v5]`，反转后 `reverse_topo_order = [v5, v4, v3, v2, v1]`。
3. **逆拓扑求导**：$v_5$ 透传 `1.0` 给 $v_3, v_4$；$v_4$ 算出 $1.0 \times 2v_1 = 4.0$ 压入 `list[v1]`；$v_3$ 算出 $(1.0\times v_2, 1.0\times v_1) = (3.0, 2.0)$ 分别压入 `list[v1]` 与 `list[v2]`；$v_2$ 汇总得 `2.0`；最后访问扇出节点 $v_1$ 时，`list[v1]` 已集齐 `[4.0, 3.0]`，经 `sum_node_list` 求和得到 `v1.grad = 7.0`，与解析偏导 $\frac{\partial L}{\partial x} = w + 2x = 7.0$ 完全吻合。

## 高阶求导与 .data 断图

读 `autograd.py` 时有三个极容易被忽略、却体现设计功力的细节：

- **天然支持高阶求导（Double Backward）**：仔细看第 4 章中所有算子的 `gradient(out_grad, node)`——它们不是在底层 `NDArray` 上直接做数值运算，而是调用高层 `TensorOp`（如 `out_grad * rhs`、`matmul(out_grad, transpose(rhs))`）！这意味着反向传播过程本身也在构建一张**二阶计算图**。因此 `v1.grad` 本身仍是一个带有 `op` 和 `inputs` 的 `Tensor`，你可以直接对 `v1.grad.sum().backward()` 再次求二阶导（Hessian-Vector Product），这在 WGAN-GP 梯度惩罚或 MAML 元学习中至关重要。
- **`.data` 与 `.detach()` 的双重语义**：正因为默认会建图，在不需要求导的地方（如优化器更新参数、`BatchNorm1d` 维护滑动平均统计量）必须显式断图。读取 `t.data` 会调用 `t.detach()`，返回一个共享底层 `cached_data` 内存句柄但 `op=None, inputs=[], requires_grad=False` 的新 `Tensor`；而写入 `p.data = new_tensor` 会触发 `@data.setter`（L264–271），在校验 `dtype` 一致后，直接把 `p.cached_data` 原地替换为 `new_tensor.realize_cached_data()`，彻底切断跨迭代步的历史图引用。
- **为什么 `sum_node_list` 写成 `reduce(add, node_list)` 而不用 Python 内置 `sum()`**（L426–431）？Python 内置的 `sum(node_list)` 默认从整数 `0` 开始累加，即计算 `((0 + g1) + g2)`！对于 `Tensor` 对象而言，`0 + g1` 会白白多构造一个无意义的 `AddScalar(0)` 计算图节点（且如果 `node_list` 里是 `TensorTuple`，`0 + TensorTuple` 还会直接触发 `TypeError` 崩溃）。改用 `functools.reduce(operator.add, node_list)`，当列表只有一个元素时零拷贝直接返回 `g1`，有多个元素时也严格只产生 $k-1$ 次张量加法。

## 与 PyTorch Autograd 差异

把 Needle 的 `autograd.py` 和 PyTorch 的 C++ Autograd 引擎放在一起对照，能立刻看清教学实现为了简洁做出的妥协，以及本仓库代码里潜伏的真实坑点：

| **机制维度** | **Needle（`autograd.py`）现状** | **PyTorch 做法与工程影响** |
|-|-|-|
| 梯度写入策略 | **直接覆写** `tenser.grad = tensor_grad`，且对**所有中间节点**都保存 `.grad` | PyTorch 仅对叶节点**累加**（`+=`，以原生支持 Gradient Accumulation），且默认释放非叶节点梯度节省显存（除非显式 `retain_grad()`） |
| 推理断图控制 | 没有 `with no_grad():` 上下文管理器；`Tensor.__init__` 默认 `requires_grad=True` | 导致 `DataLoader` 产出的输入批次默认 `requires_grad=True`，即使在 `eval()` 模式前向传播也会构建整张计算图（只能手动设 `requires_grad=False` 或使用 `.detach()`） |
| 计算图释放时机 | `backward()` 后保留整张前向图与所有中间节点的 `.grad` 直到 Python GC 回收 | PyTorch 默认 `retain_graph=False`，边反向传播边销毁已用完的 saved tensors，显著压低峰值显存 |
| **本仓库真实 Bug：`cpu` 导入错配** | `autograd.py:4` 导入了 `backend_numpy.cpu`，但 L22 从 `backend_selection` 导入时**遗漏了 `cpu`** | 在默认 `NEEDLE_BACKEND="nd"` 模式下，直接执行 `Tensor([1.0])`（未传 `device`）时，L221 的 `device = cpu()` 拿到的是 `backend_numpy.CPUDevice` 而非 `BackendDevice("cpu")`，调用 `array_api.array(..., device=device)` 会因缺少 `from_numpy` 方法直接报错！修复：将 L22 改为导入 `cpu, all_devices, Device` 并删除 L4 残留导入 |

## 小结

- `autograd.py` 以 `Op`（边）与 `Value`/`Tensor`/`TensorTuple`（节点）两套层次表达 DAG，并用 `__new__` 绕过 `__init__` 隔离叶节点与图内派生节点。
- `LAZY_MODE` 在同一套代码上统一了 Eager 即时求值与 Lazy 延迟构图；`realize_cached_data` 的记忆化与 `not requires_grad` 立即 `detach()` 共同控制计算与显存开销。
- 反向传播通过后序 DFS 反转得到逆拓扑序，所有 `op.gradient` 由高层 `TensorOp` 拼装从而天然支持高阶导数；`sum_node_list` 用 `reduce(add)` 避免了内置 `sum()` 的 `0 + Tensor` 污染。
- 本仓库在 `autograd.py:4,22` 存在 `cpu` 导入错配，且缺少 `no_grad()`、梯度累加与按需释放图机制，需在实战前优先修复。
