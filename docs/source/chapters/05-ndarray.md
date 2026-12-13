# NDArray 与后端调度

```{contents} 本页目录
:depth: 2
:local: true
```

穿透了自动微分与算子层，现在进入连接 Python 抽象与 C++/CUDA 裸内存的枢纽层：`backend_selection.py` 与 `backend_ndarray/ndarray.py`（703 行）。如果说 `autograd.py` 回答的是“如何求导”，那么这一章回答的就是**“如何在不疯狂拷贝内存的前提下表达任意高维张量变换，同时把底层硬件内核的工程量压缩到极致”**。

## 后端选择与 26 符号 ABI

启动时，`python/needle/backend_selection.py` 读取环境变量 `NEEDLE_BACKEND`（默认 `"nd"`，早期作业也曾提供 `"np"` 选项，但当前仓库已部分迁移至 `nd` 语义导致 `np` 后端无法运行真实模型）。当启用 `nd` 后端时，所有设备都被统一封装成 `BackendDevice(name, mod)` 对象（`ndarray.py:14-86`）：

- `cpu_numpy()` → 包装纯 Python 参考实现模块 `ndarray_backend_numpy`
- `cpu()` → 包装 C++ pybind11 扩展 `ndarray_backend_cpu.so`
- `cuda()` → 懒加载 CUDA pybind11 扩展 `ndarray_backend_cuda.so`（无 GPU 时 `mod=None`）

整个调度层最轻巧的一笔在于 `BackendDevice.__getattr__`（L27–28）：仅用两行 `return getattr(self.mod, name)`，就把 `ewise_add`、`matmul`、`compact` 等内核透明委托给当前绑定的后端模块。这使得 `NDArray` 内部**没有任何 `if device == "cuda": ...` 分支**——仅在 `__matmul__` 中探测 `hasattr(self.device, "matmul_tiled")` 以启用 CPU 4D 分块路径。

精确清点三套后端的导出符号表：**公共核心 ABI 为 26 个可调用符号**（`Array` + 25 个内核函数）。其中 **CPU 后端**额外导出 `matmul_tiled`（共 27 符号 + 属性 `__device_name__`、`__tile_size__`），**CUDA 后端**导出 26 符号 + 2 个属性，**NumPy 参考后端**导出 26 符号 + 1 个属性（仅 `__device_name__`，不含 `__tile_size__` 与 `matmul_tiled`）。

<callout emoji="📌">
**后端选择与首次导入边界警示**
- **勿依赖 `NEEDLE_BACKEND="np"`**：`ops_mathematic.py` 已改为调用 `NDArray` 专属方法（`a.permute`/`a.log`/`a.exp`/`a.maximum`）及与 `numpy.split` 签名冲突的 `array_api.split(A, self.axis)`，在 `np` 后端跑真实模型会报错。需纯 Python 参考执行时，请在默认 `nd` 后端下选用 `device=ndl.cpu_numpy()`。
- **非 Linux x86_64 Py3.11 主机须先重编**：仓库误提交了预编译 Linux `.so`，会抢先阻断 `import needle`，请先执行 `make clean && make lib`（详见第 8.4 节与第 9.2 节）。
</callout>

## 零拷贝视图与切片陷阱

每个 `NDArray` 实例内部只有五个核心属性：`_shape`（逻辑维度）、`_strides`（元素步长元组）、`_offset`（起始元素偏移）、`_device`（所属后端）以及 `_handle`（指向一维底层缓冲区的句柄）。只要传入已有 `handle=self._handle` 调用 `NDArray.make(...)`，就可以在 **O(1) 时间、零字节内存拷贝** 内衍生出全新的逻辑视图：

| **视图操作** | **新 `shape / strides / offset` 变换规则** | **前置约束** | **手算示例（原 `(2,3)`, `s=(3,1)`, `off=0`）** |
|-|-|-|-|
| `as_strided(sh, st)` | 直接指定 `sh, st`，沿用 `_offset` | `len(sh) == len(st)`（不检越界，极底层） | `((2,2), (3,1))` 取前两列视图 |
| `permute(axes)` | 按 `axes` 重排 `shape` 与 `strides` | `axes` 是 `0..ndim-1` 的置换 | `permute((1,0))` → `(3,2)`, `s=(1,3)` |
| `broadcast_to(sh)` | 原维为 `1` 处将新 `stride` 置 `0`，其余不变 | 要求同秩且 `old[i] in (1, new[i])` | `(1,3), s=(3,1)` → `(4,3), s=(0,1)` |
| `reshape(new_sh)` | 重算 `compact_strides(new_sh)` | **必须 `is_compact()`** 且元素总数相等 | `reshape((3,2))` → `(3,2), s=(2,1)` |
| `__getitem__(idxs)` | $n_i = \lceil (\text{stop}-\text{start})/\text{step} \rceil$，$s'_i = s_i \cdot \text{step}$，$\text{off}' = \text{off} + \sum s_i \cdot \text{start}_i$ | 仅支持正步长 `step > 0`，不支持负步长反转 | `a[1:2, 0:3:2]` → `(1,2)`, `s=(3,2)`, `off=3` |

**`NDArray.broadcast_to` 的隐蔽越界坑**（`ndarray.py:313-325`）：源码循环 `for i in range(len(self._shape)):` 逐维检查兼容，却**漏掉了前置的 `assert len(self._shape) == len(new_shape)`**。当 1D 向量 `(D,)` 被直接传给 `.broadcast_to((B, D))` 且恰巧 `B == D`（如 `MLPResNet` 默认 `100 == 100`）时，循环仅检 `i=0` 竟静默放行，造出 `shape=(100, 100)` 但 `strides=(1,)` 的损坏视图，直至后续 `compact()` 才抛出越界或段错误。

细读 `ndarray.py` 的切片代码（L330–406），你会抓出**两处隐藏在真实源码里的经典视图 Bug**：

```python
def process_slice(self, sl, dim):
    start, stop, step = sl.start, sl.stop, sl.step
    if start == None:
        start = 0
    if start < 0:
        start = self.shape[dim]         # BUG 1: 漏写了 "+ start"！应为 self.shape[dim] + start
    if stop == None:
        stop = self.shape[dim]
    if stop < 0:
        stop = self.shape[dim] + stop   # 对比 stop 这里是写对了的
    ...

def __getitem__(self, idxs):
    ...
    new_shape, new_strids = [], []
    offset = 0                          # BUG 2: 硬编码为 0，丢弃了 self._offset！应为 offset = self._offset
    for i, s in enumerate(idxs):
        start, stop, step = s.start, s.stop, s.step
        new_shape.append((stop - start + step - 1) // step)
        new_strids.append(self.strides[i] * step)
        offset += self._strides[i] * start
```

这两处 Bug 的后果立竿见影：第一处导致所有负起始下标切片（如 `a[-2:, :]`）把 `start` 错算成 `shape[dim]`，立刻触发下方 `assert stop > start` 崩溃；第二处导致所有**链式切片**（如 `b = a[2:, :]; c = b[1:, :]`）的 `c._offset` 覆盖掉 `b._offset`，静默读错内存行！此外，`NDArray.max`（L606）还遗留了一句调试用的 `print("view out shape ...")`，每次做 `LogSumExp` 都会向终端刷屏。

## compact 不变量的工程权衡

设计多维张量后端时，架构师面临一道根本性的分岔路口：**逐元素加法 `ewise_add(a, b, out)` 要不要支持非连续（strided）输入？**

PyTorch 的回答是“要”——为此构建了庞大的 C++ `TensorIterator` 引擎，动态合并连续轴、处理广播步长 0 并按维数特化向量化路径，换来极致零拷贝性能，代价是数万行高复杂度模板代码。

Needle 则做出了典型的教学级权衡：**在 26 个公共符号（CPU 含 `matmul_tiled` 共 27 个）中，只允许 3 个内核（`compact`、`ewise_setitem`、`scalar_setitem`）及主机桥接 `to_numpy` 理解 `(shape, strides, offset)`；其余 20 个计算/矩阵乘/规约内核（CUDA/NumPy 为 19 个）以及 `fill`、`from_numpy` 一律假设输入输出为一维紧凑连续缓冲区。**

来看 `ewise_or_scalar`（`ndarray.py:433-443`）如何强制守卫这条不变量：

```python
def is_compact(self):
    return (
        self._strides == self.compact_strides(self._shape)
        and prod(self.shape) == self._handle.size
    )

def compact(self):
    if self.is_compact():
        return self
    out = NDArray.make(self.shape, device=self.device)
    self.device.compact(self._handle, out._handle, self.shape, self.strides, self._offset)
    return out

def ewise_or_scalar(self, other, ewise_func, scalar_func):
    out = NDArray.make(self.shape, device=self.device)
    if isinstance(other, NDArray):
        assert self.shape == other.shape, "operation needs two equal-sized arrays"
        ewise_func(self.compact()._handle, other.compact()._handle, out._handle)
    else:
        scalar_func(self.compact()._handle, other, out._handle)
    return out
```

这套权衡的收益与代价一目了然：

- **收益**：所有 16 个逐元素/标量内核在 C++ 和 CUDA 里全部退化成 3 行扁平 `for (i = 0; i < size; ++i)` 或 `gid = blockIdx.x * blockDim.x + threadIdx.x`，既天然满足最高效的线性顺序访存与 GPU 合并读写，又让整个 C++/CUDA 后端代码量缩减了 80%。
- **代价**：每次对广播视图（例如 `Linear` 中的 `bias.broadcast_to((B, out))`）或转置视图（`X.T`）执行逐元素运算或 `MatMul` 时，都会先物化一份连续副本——原本零拷贝的广播在这一步变成了一次 $O(B \cdot D)$ 的显式内存分配与搬运。这是教学简洁性与生产零拷贝吞吐之间最真实的工程取舍。

## 4D 分块打包与尾维规约

在“只让 3 个内核理解 stride”的原则下，Needle 用极其优雅的视图组合技优雅化解了两个复杂问题：**CPU 4D 分块矩阵乘**与**任意轴规约**。

### as_strided 实现 4D 块打包

当运行在 CPU 后端且 $m, n, p$ 均为 `TILE = 8` 的整数倍时，`NDArray.__matmul__`（L543–563）并不要求 C++ 后端去写复杂的 2D 跳行索引，而是直接在 Python 层调用三行视图变换把 2D 矩阵重新排布成 4D 块连续内存：

```python
def tile(a, tile):
    return a.as_strided(
        (a.shape[0] // tile, a.shape[1] // tile, tile, tile),
        (a.shape[1] * tile, tile, a.shape[1], 1),
    )

t = self.device.__tile_size__      # CPU 上 t = 8
a = tile(self.compact(), t).compact()
b = tile(other.compact(), t).compact()
out = NDArray.make((a.shape[0], b.shape[1], t, t), device=self.device)
self.device.matmul_tiled(a._handle, b._handle, out._handle, m, n, p)
# 还原：(m/t, p/t, t, t) --permute--> (m/t, t, p/t, t) --compact+reshape--> (m, p)
return out.permute((0, 2, 1, 3)).compact().reshape((self.shape[0], other.shape[1]))
```

**手算验证这四个神奇的步长**：设 $A$ 是 $16 \times 24$ 连续矩阵（`strides = (24, 1)`），分块大小 $t = 8$。我们想按逻辑坐标 $(I, J, i, j)$ 定位第 $(I, J)$ 个 $8\times 8$ 小块里的第 $(i, j)$ 个元素，它在原矩阵的行列坐标为 $(8I + i, \; 8J + j)$，因此线性物理地址为：

$$(8I + i)\cdot 24 + (8J + j) = (24 \times 8)\cdot I + 8 \cdot J + 24 \cdot i + 1 \cdot j$$

提取四个系数恰好是 `(a.shape[1] * t, t, a.shape[1], 1) = (192, 8, 24, 1)`。紧跟一次 `.compact()`，通用的 `Compact` 内核便把每个 $8\times 8$ 子块的 64 个元素连续打包进 256 字节，喂给 C++ 的 `MatmulTiled`。

算完后输出 `out` 形状为 $(m/t, p/t, t, t)$；要让行块 $I$ 紧跟块内行 $i$、列块 $J$ 紧跟块内列 $j$，只需 `permute((0, 2, 1, 3))` 排成 $(m/t, t, p/t, t)$，再 `compact().reshape((m, p))` 即还原为标准 2D 矩阵。

### reduce_view_out 尾维规约

同样地，`NDArray.reduce_view_out(axis, keepdims)`（L573–597）让底层 `reduce_sum` / `reduce_max` 彻底免于处理多维 `axis`：`axis is None` 时直接 `compact().reshape((1, ..., size))` 拉平；指定单轴时先用 `permute` 把目标轴换到**最后一维**再 `compact()`，底层只需按固定长度 `reduce_size = view.shape[-1]` 顺序扫描即可（因此 L585 断言 `len(axis) == 1`，多轴规约需逐轴迭代）。

**真实运行时阻塞 Bug（`ndarray.py:584-596`）**：`reduce_view_out` 解包单轴后漏了负轴归一化 `if axis < 0: axis += self.ndim`。当 `SoftmaxLoss`、`LogSumExp` 或 `LayerNorm1d` 传入 `axes=(-1,)` 时，列表推导 `[a for a in range(self.ndim) if a != axis]` 无法过滤 `-1`，拼出长度 `ndim + 1` 的非法置换元组传给 `permute`，导致所有负轴规约在 `nd` 后端立即崩溃。

## 小结

- `BackendDevice.__getattr__` 通过 26 个公共可调用符号（CPU 额外导出 `matmul_tiled` 共 27 个）实现了零分支的设备代理；务必以 `nd` + `cpu_numpy()` 替代已断裂的 `NEEDLE_BACKEND="np"`。
- `as_strided`、`permute`、`broadcast_to`、`reshape` 与切片全部在 O(1) 时间内操作 `(shape, strides, offset)` 完成零拷贝视图变换。
- 仅 3 个跨步内核（`compact`/`ewise_setitem`/`scalar_setitem`）加 `to_numpy` 理解步长，其余内核依靠 `.compact()` 守卫退化为极简 1D 连续循环，以额外拷贝换取 80% 后端代码缩减。
- 利用 `as_strided → compact` 与 `reduce_view_out`，Python 层零额外 C++ 代码即完成了 CPU 4D 分块打包与任意轴尾维规约；但须先修复 `ndarray.py` 的负轴规约、切片负 `start`/`offset` 与 `broadcast_to` 秩检查四处缺陷。
