# 数学与系统前置基础

```{contents} 本页目录
:depth: 2
:local: true
```

在写下第一行 `class Tensor` 之前，必须先建立五块底座认知：自动微分为什么选反向模式、计算图为何需要拓扑排序、多维张量如何用三元组映射一维内存、硬件性能为何受限于算术强度，以及 Python 如何零开销调用 C++/CUDA 编译产物。后面每一章的工程选择，几乎都能回溯到这五条第一性原理。

## 前向与反向自动微分

求导在科学计算中有四种经典手段，先看清它们为何不适合现代神经网络：

- **手工求导**：像 2012 年之前手推 CNN 反向传播公式那样容易出错，模型结构一旦改动，导数代码全部返工。
- **数值微分（有限差分）**：用 $\frac{f(x + \epsilon e_i) - f(x - \epsilon e_i)}{2\epsilon}$ 近似偏导。对百万参数的模型需要做百万次前向传播，且受限于浮点舍入误差与截断误差的矛盾——它只能用作单测里的**梯度检验（Gradient Checking）**，不能用于训练。
- **符号微分**：像 SymPy 那样对表达式做代数展开，面对深层残差网络和循环控制流会产生指数级“表达式膨胀”（Expression Swell），重复计算同一子表达式。
- **自动微分（Automatic Differentiation, AD）**：在程序执行的**数值轨迹**上逐个基本算子应用链式法则，把中间结果复用起来，精确到机器浮点精度，且时间复杂度与一次前向传播同阶。

自动微分按链式法则的结合方向分为两种模式。设可微映射 $f: \mathbb{R}^n \to \mathbb{R}^m$ 由 $L$ 个复合算子组成，其完整雅可比矩阵为 $J = \frac{\partial y}{\partial x} \in \mathbb{R}^{m \times n}$：

- **前向模式（Forward-Mode AD / JVP）**：从输入向输出递推方向导数（Tangent）$\dot{v}_i = \frac{\partial v_i}{\partial x_k}$，单次遍历计算一次**雅可比—向量积（Jacobian-Vector Product）**$J \cdot v$（其中 $v \in \mathbb{R}^n$）。要得到完整的 $J$，需要分别代入 $n$ 个标准基向量 $e_1, \dots, e_n$，代价为 $O(n)$ 次前向传播。
- **反向模式（Reverse-Mode AD / VJP）**：先做一次前向计算并缓存中间激活，再从输出向输入递推**伴随量（Adjoint）**$\bar{v}_i = \frac{\partial L}{\partial v_i}$，单次反向遍历计算一次**向量—雅可比积（Vector-Jacobian Product）**$u^\top J$（其中 $u \in \mathbb{R}^m$）。要得到完整 $J$ 只需 $O(m)$ 次反向传播。

算一笔决定性的账：深度学习训练映射的是“极高维参数空间 → 标量损失函数”，即 $n \in [10^6, 10^{11}]$ 而 $m = 1$。此时：

前向模式代价：$O(n) \approx 10^9$ 次前向传播；反向模式代价：$O(m) = 1$ 次前向传播 + $1$ 次反向传播。

这就是现代深度学习框架（PyTorch、JAX、TensorFlow、Needle）无一例外选择反向模式 AD 的数学必然。但反向模式也有明确代价：前向模式边算边丢弃中间值，内存与网络深度无关；反向模式为了回传局部导数（例如 $y = x_1 x_2$ 求导依赖前向的 $x_1, x_2$），**必须缓存整条前向路径上的中间激活**。

对深度为 $L$、批大小为 $B$、隐层宽度为 $D$ 的网络，每层都需保存多组形状为 $(B, D)$ 的张量（线性层输入、归一化中间态、ReLU 掩码等），激活显存以 $O(L \cdot B \cdot D)$ 随深度线性膨胀——在大批大小或长序列训练中很快就会远超参数本身。

工业界打破这道显存墙的标准手段是**激活检查点（Activation Checkpointing / Rematerialization）**：前向每隔 $\sqrt{L}$ 层仅保留一个检查点，丢弃段内中间张量；反向回溯到该段时，再从最近检查点**重算前向激活**。标准训练每步约 $1 + 2 = 3$ 倍前向算力，引入检查点后多花 1 次前向（总计约 4 倍，即仅增约 **33% 计算开销**），即可把激活显存从 $O(L)$ 压至 $O(\sqrt{L})$。

## 计算图与拓扑排序

把一段前向张量计算抽象成有向无环图（DAG）$G = (V, E)$：节点 $v_i \in V$ 代表张量值（`Value` / `Tensor`），有向边 $(v_j \to v_i) \in E$ 表示 $v_i$ 由算子 `op` 以 $v_j$ 为输入生成。当节点 $v_i$ 同时作为多个下游算子的输入（例如残差连接 `x + fn(x)` 或多处复用同一权重）时，就会产生**扇出（Fan-out）**结构。

依据多元链式法则，节点 $v_i$ 的完整伴随量等于其所有直接下游节点传回的偏伴随之和：

$$\bar{v}_i = \frac{\partial L}{\partial v_i} = \sum_{k \in \text{children}(i)} \bar{v}_{k \to i} = \sum_{k \in \text{children}(i)} \left(\frac{\partial v_k}{\partial v_i}\right)^\top \bar{v}_k$$

这里暗藏一个关键调度约束：**在启动节点** $v_i$ **自身的 `op.gradient` 向上游传播之前，必须保证它的全部下游节点** $k \in \text{children}(i)$ **都已经完成求导并把偏伴随贡献** $\bar{v}_{k \to i}$ **汇入** $v_i$。

如果不按顺序调度而做朴素递归求导，一个拥有 $D$ 层残差块的网络（每层扇出为 2）会让路径数量膨胀到 $2^D$，导致指数级重复计算。而沿着计算图的**逆拓扑序（Reverse Topological Order）**线性扫描，每个节点恰好在所有下游完成后才被访问一次，总计算量严格收口到 $O(|V| + |E|)$——这正是 `autograd.py` 中 `find_topo_sort` 存在的意义。

## 张量内存模型与 stride

无论是 CPU 内存（DRAM）还是 GPU 显存（HBM），物理硬件上都不存在“三维数组”或“四维张量”，只有一段从地址 0 开始线性编址的一维字节序列。多维张量本质上是建立在这段扁平存储缓冲区（Storage / Handle）之上的**逻辑视图（View）**，由三元组 `(shape, strides, offset)` 唯一刻画。

对于任意 $d$ 维张量，逻辑坐标 $(i_0, i_1, \dots, i_{d-1})$（满足 $0 \le i_k < \text{shape}[k]$）对应的物理元素下标由统一的线性仿射公式给出：

$$\text{idx}_{\text{phys}}(i_0, i_1, \dots, i_{d-1}) = \text{offset} + \sum_{k=0}^{d-1} i_k \cdot \text{strides}[k]$$

（注：Needle 的 `strides` 以**元素个数**为单位，与 NumPy/PyTorch 以**字节数**为单位相差一个 `sizeof(float32) = 4` 系数，桥接时由 `to_numpy` 乘以 `ELEM_SIZE` 转换。）

在标准的 C 语言**行主序紧凑（Row-Major Compact）**布局下，最后一个维度在内存中相邻，步长由后向前累乘得到：

$$s_{\text{compact}}[d-1] = 1, \qquad s_{\text{compact}}[k] = \prod_{j=k+1}^{d-1} \text{shape}[j]$$

**手算示例**：设三维紧凑张量 `A` 的 `shape = (2, 3, 4)`、`offset = 0`，则紧凑步长为 `strides = (3×4, 4, 1) = (12, 4, 1)`，元素 `A[1, 2, 3]` 落在底层一维数组的下标 $0 + 1\times 12 + 2\times 4 + 3\times 1 = 23$。

此时若执行 `B = A.permute((0, 2, 1))`（交换最后两维），底层 24 个 `float32` 一字节都不搬，只需生成新视图 `shape = (2, 4, 3)`、`strides = (12, 1, 4)`、`offset = 0`；逻辑坐标 `B[1, 3, 2]` 映射到 $1\times 12 + 3\times 1 + 2\times 4 = 23$，正好指向同一物理元素。

更巧妙的是，只要允许 `strides[k] = 0`，就能用 O(1) 内存实现任意维度的**零拷贝广播（Broadcast）**：沿该维度无论下标 $i_k$ 取几，乘以步长 0 后都落回同一个物理地址。第 5 章我们将看到，Needle 的 `permute`、`broadcast_to`、切片 `__getitem__` 与 4D 矩阵分块视图 `as_strided` 全部建立在这条单一的寻址公式之上。

## Roofline 与算术强度

写完能跑通单测的矩阵乘法后，紧接着就会撞上性能墙：为什么同样是 $2N^3$ 次浮点运算，朴素三循环 C++ 比分块 SIMD 慢 10 倍，朴素 CUDA 核函数比共享内存分块慢一个数量级？答案要靠**Roofline 模型**与**算术强度（Arithmetic Intensity, AI）**来算账：

$\mathrm{Arithmetic\ Intensity} = \frac{\mathrm{FLOPs}}{\mathrm{Bytes\ Transferred\ from\ Main\ Memory}}$（单位：FLOP/Byte）

任何计算芯片都有两条天花板：峰值算力 $P_{\text{peak}}$（FLOP/s）与主存带宽 $B_{\text{mem}}$（Byte/s），两者比值 $I_{\text{ridge}} = P_{\text{peak}} / B_{\text{mem}}$ 构成屋脊转折点（现代 CPU 约 10～30 FLOP/Byte，现代 GPU FP32/TensorCore 约 15～300+ FLOP/Byte）。当算子的实际 AI 低于转折点时属于 **Memory-Bound（访存受限）**，核心大部分时间在干等数据从 DRAM/HBM 运过来；高于转折点时才进入 **Compute-Bound（算力受限）**。

| **算子类型（FP32，每元素 4B）** | **计算量（FLOPs）** | **最低主存搬运（Bytes）** | **理论算术强度与瓶颈类型** |
|-|-|-|-|
| 逐元素加法 `EWiseAdd`（长 $N$） | $N$ | $3 \times 4N = 12N$（2 读 1 写） | $1/12 \approx 0.083$ FLOP/B —— 极度 **Memory-Bound** |
| 规约求和 `ReduceSum`（长 $N$） | $N$ | $4N$（1 读 1 标量写） | $0.25$ FLOP/B —— **Memory-Bound** |
| 朴素 GEMM（$N\times N$，无分块缓存） | $2N^3$ | 最坏每次内循环读 2 数：$8N^3$ | $0.25$ FLOP/B —— 退化成 **Memory-Bound** |
| 分块 GEMM（块大小 $T$ 驻留片上） | $2N^3$ | $4 \cdot (2 N^3 / T + N^2) \approx 8N^3 / T$ | $T / 4$ FLOP/B —— 随块大小 $T$ 线性抬升至 **Compute-Bound** |

这张表把 CPU 与 GPU 的优化统一到了同一个核心机制上：**通过 Tiling（分块）最大化片上数据复用**。

- **CPU 侧**：主存延迟约 100 ns，L1d 缓存（32～48 KB）延迟仅 \~1 ns，且按 **64 字节 Cache Line**（16 个 `float32`）成块加载；同时单核配备 256-bit AVX2 向量寄存器（单指令并行算 8 个 `float32` FMA）。把 `TILE=8` 的子块连续打包对齐后，三个子块仅占 $3 \times 8 \times 8 \times 4 = 768$ 字节，完全锁在 L1 中并喂饱 SIMD 流水线。
- **GPU 侧**：HBM 延迟约 400 周期，SM 片上 **Shared Memory** 延迟仅 \~20 周期；硬件以 **32 线程 Warp** 为最小调度单位（SIMT 锁步执行），全局内存控制器会把一个 Warp 内连续访问的地址合并为 128 字节事务（**Coalesced Access**）。因此 GPU 分块不仅要选足额的 `TILE` 填满 Warp，更要保证 `threadIdx.x`（Warp 内相邻 lane）映射到内存连续的列维度。

## CMake 与 pybind11 桥接

Python 的动态性与开发效率适合表达计算图与网络层，但其解释器循环在张量元素级计算上比 C++ 慢 100～1000 倍。`dl-framework` 采用 **Python 编排 + C++/CUDA 算子库 + pybind11 零样板胶水** 的经典双层结构。打开仓库根目录的 `Makefile` 与 `CMakeLists.txt`，可以看到完整的编译交付链路：

```cmake
cmake_minimum_required(VERSION 3.5)
project(needle C CXX)
cmake_policy(SET CMP0146 OLD)

# 编译选项：开启 O2 与本机指令集（允许自动生成 AVX2/NEON SIMD 指令）
set(CMAKE_CXX_FLAGS "-std=c++11 -O2 -march=native ${CMAKE_CXX_FLAGS}")
set(CMAKE_CUDA_STANDARD 14)

# CPU 后端：编译 src/ndarray_backend_cpu.cc 为 Python 原生扩展模块
add_library(ndarray_backend_cpu MODULE src/ndarray_backend_cpu.cc)
pybind11_extension(ndarray_backend_cpu)
set_target_properties(ndarray_backend_cpu PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/needle/backend_ndarray
  CXX_VISIBILITY_PRESET "hidden"
)
# macOS 下允许扩展模块延迟绑定 Python 解释器符号
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
  set_property(TARGET ndarray_backend_cpu PROPERTY LINK_OPTIONS -undefined dynamic_lookup)
endif()

# CUDA 后端：条件编译，通过 nvidia-smi 自动探测 SM 架构，无卡时回退 sm_37
find_package(CUDA)
if(CUDA_FOUND)
  CUDA_ADD_LIBRARY(ndarray_backend_cuda MODULE src/ndarray_backend_cuda.cu OPTIONS ${ARCH_FLAGS})
  ...
endif()
```

有三个不起眼但非常关键的工程细节藏在构建脚本里：

1. **`-O2 -march=native` 是 CPU `AlignedDot` 向量化的前提**：如果去掉 `-march=native`，编译器默认只按古老的 SSE2 目标生成指令，第 6 章里精心写的 `__restrict__` 和 `__builtin_assume_aligned` 将无法触发 256-bit AVX2 FMA 指令。
2. **`LIBRARY_OUTPUT_DIRECTORY` 直接指向 `python/needle/backend_ndarray/`**：运行 `make` 后生成的 `ndarray_backend_cpu.cpython-*.so` 与 `ndarray_backend_cuda.cpython-*.so` 直接落盘到 Python 包目录内，因此 `from . import ndarray_backend_cpu` 无需 `pip install` 即可原地生效。
3. **条件编译与运行时懒加载解耦**：在没有 NVIDIA GPU 的机器（如 macOS 笔记本）上，`CMakeLists.txt` 跳过 CUDA 目标；对应地，`ndarray.py:59-66` 的 `cuda()` 用 `try/except ImportError` 捕获缺失的 `.so`，返回一个 `mod=None` 的占位 `BackendDevice("cuda", None)`，通过 `cuda().enabled()` 返回 `False` 优雅降级。

（注：仓库中意外提交了预编译的 Linux x86_64 Python 3.11 产物 `ndarray_backend_cpu.cpython-311-x86_64-linux-gnu.so`，且第 3 行 `CMP0146 OLD` 在 CMake ≥ 3.27 会发出废弃警告并在 CMake 4.0+ 报错；本地首次构建请务必先执行 `make clean && make lib`，详见第 8.4 节。）

## 小结

- 深度学习是极高维参数到标量损失的映射（$n \gg m = 1$），反向模式 AD（VJP）以单次前向 + 单次反向的代价求全梯度，但必须缓存 $O(L \cdot B \cdot D)$ 前向激活（生产中可用 Activation Checkpointing 以约 33% 额外算力换取 $O(\sqrt{L})$ 显存）。
- 逆拓扑序遍历保证每个扇出节点在全部下游偏伴随汇合后恰好求导一次，复杂度从指数级收敛至 $O(|V|+|E|)$。
- 所有零拷贝视图操作（转置、切片、广播、分块）都统一在单一仿射寻址公式 $\mathrm{offset} + \sum i_k \cdot \mathrm{strides}[k]$ 之上。
- Roofline 模型指出逐元素/规约算子天然 Memory-Bound，而 GEMM 必须靠 CPU L1/AVX2 分块或 GPU Shared Memory 分块抬高算术强度至 Compute-Bound。
