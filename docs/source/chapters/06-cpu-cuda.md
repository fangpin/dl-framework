# CPU 与 CUDA 原生后端

```{contents} 本页目录
:depth: 2
:local: true
```

现在揭开最后一层幕布：三个平行的 L1 后端——`ndarray_backend_numpy.py`、`src/ndarray_backend_cpu.cc` 与 `src/ndarray_backend_cuda.cu`。这一章我们不只讲“怎么写对”，更重点剖析 CPU 对齐向量化与 GPU 共享内存分块背后的硬件微架构账本，并逐行解剖本仓库 CUDA `MatmulKernel` 的三个教科书级缺陷。

## NumPy 参考基线后端

在写任何 C++ 或 CUDA 代码之前，先用高层语言写出一个 100% 可信的**参考规格实现（Reference Oracle）**是系统工程的最佳实践。`python/needle/backend_ndarray/ndarray_backend_numpy.py` 仅用 117 行就完整实现了全部 **26 个公共 ABI 符号**（加 1 个模块属性 `__device_name__`，不含 CPU 专属的 `matmul_tiled` 与 `__tile_size__`），其中最精妙的是第 18–41 行的跨步桥接：

```python
def to_numpy(a, shape, strides, offset):
    return np.lib.stride_tricks.as_strided(
        a.array[offset:], shape, tuple([s * _datetype_size for s in strides])
    )

def compact(a, out, shape, strides, offset):
    out.array[:] = to_numpy(a, shape, strides, offset).flatten()

def ewise_setitem(a, out, shape, strides, offset):
    to_numpy(out, shape, strides, offset)[:] = a.array.reshape(shape)

def scalar_setitem(size, val, out, shape, strides, offset):
    to_numpy(out, shape, strides, offset)[:] = val
```

借助 `np.lib.stride_tricks.as_strided` 直接构造共享底层 `a.array[offset:]` 内存的 NumPy 视图，`compact` 只需 `.flatten()`（按行主序强制连续拷贝），`ewise_setitem` 与 `scalar_setitem` 只需往视图原地赋值！这 117 行代码既是 macOS/无编译器环境下的可用兜底后端，更是后续测试 C++ 和 CUDA 后端时的黄金数值基准。

## CPU 对齐内存与跨步迭代

走进 `src/ndarray_backend_cpu.cc`（467 行），首先映入眼帘的是底层存储结构 `AlignedArray`（L12–33）：

- **256 字节强制对齐**：构造函数不调用普通的 `malloc`，而是调用 `posix_memalign((void **)&ptr, 256, size * sizeof(float))`。为什么选 256 字节？一方面 AVX2 的 32 字节（8 float）对齐加载指令 `vmovaps` 和 CPU 64 字节 Cache Line 都需要严格对齐；另一方面一个 `8×8` 的 `float32` 分块恰好占 $64 \times 4 = 256$ 字节，256 字节对齐保证了 4D 数组中**每一个子块的起始地址都天然落在新 Cache Line 与 32B 向量边界上**，零跨行撕裂！
- **里程表式多维跨步迭代器 `HasNextOffset`（L44–66）**：在任意未知维数 $d$ 下（可能 1D 也可能 6D），不能硬写嵌套 `for` 循环，因此 CPU 后端维护一个坐标向量 `offsets = [0, 0, ..., 0]`，每一步像汽车里程表一样从最后一维 `i = d - 1` 往前加 1 并逢 `shape[i]` 进位归零，同时按点积计算物理偏移 `nextOffset += offsets[i] * strides[i]`；当全部坐标重新滚回全 0 时，`std::any_of` 返回 `false` 终止 `do-while` 循环。`Compact`、`EwiseSetitem` 与 `ScalarSetitem` 全部复用了这个仅 20 行的通用引擎。

（工程细节提醒：在 `Compact` 中，每次推进坐标都要重新遍历一遍 `offsets` 做 $d$ 次乘加；更快的写法是在进位时做增量更新 `nextOffset += strides[i]`、归零时减去 `(shape[i] - 1) * strides[i]`，把每次迭代开销从 $O(d)$ 压到均摊 $O(1)$。另外当张量存在长度为 0 的维度时，`do-while` 会多执行一次，需前置判空。）

## CPU 分块矩阵乘法与 SIMD

对比 `ndarray_backend_cpu.cc` 中朴素 `Matmul`（L275–297）与分块 `MatmulTiled` + `AlignedDot`（L299–370），是理解现代 CPU 缓存与 SIMD 的绝佳教材：

```cpp
inline void AlignedDot(const float *__restrict__ a, const float *__restrict__ b,
                       float *__restrict__ out) {
  // 告知编译器：三个指针无内存重叠 (__restrict__)，且地址严格按 32 字节 (8 float) 对齐
  a = (const float *)__builtin_assume_aligned(a, TILE * ELEM_SIZE);
  b = (const float *)__builtin_assume_aligned(b, TILE * ELEM_SIZE);
  out = (float *)__builtin_assume_aligned(out, TILE * ELEM_SIZE);

  for (size_t i = 0; i < TILE; ++i) {
    for (size_t j = 0; j < TILE; ++j) {
      for (size_t k = 0; k < TILE; ++k) {
        out[i * TILE + j] += a[i * TILE + k] * b[k * TILE + j];
      }
    }
  }
}

void MatmulTiled(const AlignedArray &a, const AlignedArray &b,
                 AlignedArray *out, uint32_t m, uint32_t n, uint32_t p) {
  for (size_t i = 0; i < m * p; ++i) out->ptr[i] = 0.;
  for (size_t i = 0; i < m / TILE; i++) {
    for (size_t j = 0; j < p / TILE; j++) {
      float *_out = out->ptr + i * p * TILE + j * TILE * TILE;
      for (size_t k = 0; k < n / TILE; k++) {
        const float *_a = a.ptr + i * n * TILE + k * TILE * TILE;
        const float *_b = b.ptr + k * p * TILE + j * TILE * TILE;
        AlignedDot(_a, _b, _out);
      }
    }
  }
}
```

拆解这段代码里的三层硬件加速机制，再指出一个可以再提速 2～3 倍的细节：

1. **消除指针别名（`__restrict__`）**：在 C++ 中，编译器默认必须悲观假设 `out` 的内存区域可能和 `a` 或 `b` 重叠，因此不敢把 `out[i*8+j]` 放进寄存器累加或重排循环。加上 `__restrict__` 后，编译器获准放手做循环展开与向量化。
2. **对齐断言（`__builtin_assume_aligned(ptr, 32)`）**：因为 4D 数组每个子块大小是 256B（32B 的整数倍）且基址 256B 对齐，每一个 `_a`、`_b`、`_out` 都严格满足 32 字节对齐。在 `-O2 -march=native` 下，编译器能直接发射对齐的 256-bit AVX2 FMA 指令，无须生成昂贵的“头部/尾部未对齐标量剥离循环”。
3. **值得追问的微架构细节：`i-j-k` vs. `i-k-j` 循环序**：注意看仓库 `AlignedDot` 第 326–331 行的内循环序是 `i-j-k`——内层沿 `k` 遍历时，`b[k * 8 + j]` 每次跨越 8 个 float（32 字节），不是连续访存，编译器只能先做非连续 Gather 或标量点积再水平规约；如果只把内层两行互换成 **`i-k-j`**，那么固定 `a[i*8+k]`（广播到一整条 YMM 寄存器 `vbroadcastss`），沿 `j = 0..7` 对连续的 `b[k*8 + 0..7]` 和 `out[i*8 + 0..7]` 恰好发射 **1 条纯连续的 8-wide `vfmadd231ps` 指令**！这是一个改动两行代码即可立竿见影的经典 CPU 微内核优化。

## CUDA 显存管理与跨步反算

转入 GPU 世界（`src/ndarray_backend_cuda.cu`，649 行），CPU 与 GPU 分离的物理内存空间（Host DRAM vs. Device HBM）带来了四个全新系统问题，Needle 逐一给出了标准解法：

- **显存 RAII 管理（`CudaArray`，L17–29）**：构造时调 `cudaMalloc(&ptr, size * 4)`，析构时自动 `cudaFree(ptr)`；经 `py::return_value_policy::take_ownership` 绑定后，Python 垃圾回收 `NDArray` 时自动释放显存，无需手工管理。
- **为什么必须把 `std::vector` 转成定长结构体 `CudaVec`（L46–61）？**CUDA 核函数运行在设备端，不能直接解引用主机端 `std::vector::data()` 指针（会触发非法访存）。`CudaVec` 把最多 `MAX_VEC_SIZE = 8` 个 `int32_t` 装进普通 POD 结构体，按**值传递**塞进 CUDA kernel 参数缓冲（位于高速 Constant Memory），省去了为 `shape`/`strides` 单独做 `cudaMalloc + cudaMemcpy` 的延迟开销！
- **`to_numpy` 的 `py::capsule` 零二次拷贝生命周期（L591–611）**：将显存拷回主机 `host_ptr = malloc(...)` 后，用 `py::capsule deallocate_buffer(host_ptr, [](void *p) { free(p); })` 把所有权连同自定义释放器一起移交给返回的 NumPy 数组，这样既避免了额外一次 Host-to-Host 拷贝，又杜绝了 C 堆内存泄漏。
- **无状态并行坐标反算（`CompactKernel`，L85–111）**：GPU 上成千上万个线程同时执行，无法共享 CPU 那种有状态的里程表 `offsets`。每个线程根据全局编号 `gid = blockIdx.x * blockDim.x + threadIdx.x`，通过反向取模/整除把一维线性编号 `gid` 独立反算成多维逻辑坐标再乘以步长（见下方代码）。

```cpp
size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
if (gid < size) {
  size_t idx = gid;
  for (int i = shape.size - 1; i >= 0; --i) {
    offset += (idx % shape.data[i]) * strides.data[i];
    idx /= shape.data[i];
  }
  out[gid] = a[offset];
}
```

注：`ScalarSetitem` 在 L173–190 尚未实现，函数体为 `assert(false && "Not Implemented");`；另外 `EwiseSetitem` L168 启动网格用的是 `CudaOneDim(out->size)` 而内核判断用的是 `a.size`，虽然不会越界，但写入小切片时会多启动大量空转线程，改为 `CudaOneDim(a.size)` 更佳。

## CUDA 共享内存 GEMM 与缺陷审计

### 协作分块与三大缺陷

把 CPU 4D 分块与 CUDA 共享内存分块并排放在一起看，两套硬件在存储层级上的同构性与差异一目了然：

![飞书画板](../assets/images/whiteboard-6fe5cdebeffd6da0.svg)

GPU 端 `MatmulKernel` 的核心思想是**协作加载（Cooperative Fetching）**：把输出矩阵 `out(M×P)` 划成若干 $\text{TILE} \times \text{TILE}$ 小块，每个 Thread Block 负责计算其中一块。沿归约维度 $N$ 每次推进一个 `TILE` 步长，块内每个线程从慢速 HBM 各搬 1 个 `A` 与 1 个 `B` 元素进高速 `__shared__` 数组 `a_tile`、`b_tile`，再从共享内存连读 `TILE` 次累加到寄存器 `sum`（将 HBM 带宽压力直降 `TILE` 倍）。

每轮迭代都必须放**两次 `__syncthreads()`**：第一次确保整块数据加载完毕再开始乘加；第二次确保所有线程读完本轮共享内存后，跑得快的线程才能进入下一轮 `i+1` 覆盖写入。

现在请拿出放大镜，逐行审计仓库 `src/ndarray_backend_cuda.cu` 第 443–484 行的真实实现：

```cpp
#define TILE 4   // 缺陷 2：dim3(4, 4, 1) 仅 16 线程/块，连 1 个 32 线程 Warp 都填不满！

__global__ void MatmulKernel(const scalar_t *a, const scalar_t *b,
                             scalar_t *out, uint32_t M, uint32_t N, uint32_t P) {
  __shared__ scalar_t a_tile[TILE][TILE];
  __shared__ scalar_t b_tile[TILE][TILE];

  // 缺陷 3：threadIdx.x 映射到矩阵行 x，导致同一 Warp 相邻线程跨步 N/P 非合并访存！
  size_t x = threadIdx.x + blockIdx.x * blockDim.x;
  size_t y = threadIdx.y + blockIdx.y * blockDim.y;

  size_t cnt = (N + TILE - 1) / TILE;
  scalar_t sum = 0;
  for (size_t i = 0; i < cnt; i++) {
    // 缺陷 1：加载 a_tile 漏检 x < M；加载 b_tile 漏检 y < P！当 M 或 P 非 TILE 倍数时越界读全局显存！
    if ((i * TILE + threadIdx.y) < N) {
      a_tile[threadIdx.x][threadIdx.y] = a[x * N + i * TILE + threadIdx.y];
    }
    if ((i * TILE + threadIdx.x) < N) {
      b_tile[threadIdx.x][threadIdx.y] = b[(i * TILE + threadIdx.x) * P + y];
    }
    __syncthreads();
    if (x < M && y < P) {
      for (size_t j = 0; j < TILE; j++)
        if (i * TILE + j < N)
          sum += a_tile[threadIdx.x][j] * b_tile[j][threadIdx.y];
    }
    __syncthreads();
  }
  if (x < M && y < P) out[x * P + y] = sum;
}
```

这段代码堪称学习 CUDA 性能调优与正确性审计的绝佳反面与正面教材，逐条拆解它的**三大缺陷与工业级演进路径**：

1. **缺陷 1（正确性）：缺失行列边界保护导致的显存越界读**：当 $M=5, N=4, P=4$、`TILE=4` 时，第 2 个行块中的线程 `x = 5, 6, 7` 满足 `i*TILE + threadIdx.y < N`，却完全没有检查 `x < M`，直接去读 `a[5*4 + ...]` 越界地址，在开启 `compute-sanitizer` 或临界页边界上会直接触发 `cudaErrorIllegalAddress`！修复方式：加载条件必须同时写全 `(x < M && i*TILE + ty < N)` 与 `(y < P && i*TILE + tx < N)`，否则写入 `0.0f`。
2. **缺陷 2（吞吐减半）：`TILE = 4` 导致每个 Warp 一半线程永久闲置**：NVIDIA GPU 硬件以 32 线程为最小 Warp 调度单元。`dim3(4, 4, 1)` 每个 Block 只有 16 个线程，SM 每次发射指令时另外 16 个 lane 全部被屏蔽空转，且算术强度仅抬升 $4/4 = 1$ FLOP/Byte，远未触达 Compute-Bound。工业实现至少取 `TILE = 16`（256 线程 = 8 个完整 Warp）或 `32`。
3. **缺陷 3（带宽浪费）：`threadIdx.x` 映射到行导致非合并访存（Uncoalesced Access）**：在 CUDA 线程索引布局里，`threadIdx.x` 变化最快，相邻的 `threadIdx.x = 0, 1, 2, ...` 属于同一个 Warp。把 `x = blockIdx.x * TILE + threadIdx.x` 当作行号后，同一 Warp 里的相邻线程去读 `a[x * N + col]` 或写 `out[x * P + y]` 时地址间隔高达 $N$ 或 $P$ 个 float，原本 1 次 128B 合并事务被撕裂成多达 32 次分散事务！修复时需将核函数内的行列映射互换为 `col = blockIdx.x * TILE + threadIdx.x; row = blockIdx.y * TILE + threadIdx.y;`，让 `a_tile[ty][tx]`、`b_tile[ty][tx]` 与 `out[row * P + col]` 全部实现合并读写——**但切记同步互换主机侧 `Matmul()` 的 `grid_x` 与 `grid_y`（见下方警示块）**！
4. **通往 cuBLAS 级的下一步：Register Tiling（线程粗化）与双缓冲**：在共享内存分块之上，让每个线程计算一个 $V \times V$（如 $4 \times 4$ 或 $8 \times 8$）的输出微块，把 `a_tile` 与 `b_tile` 进一步缓存到寄存器数组 `reg_a[V]`、`reg_b[V]` 中做外积累加，可将 Shared Memory 访问再降 $V$ 倍，逼近硬件 FP32 峰值吞吐。

<callout emoji="📌">
**联动约束：互换核函数 `col`/`row` 时必须同步互换主机侧 `grid_x`/`grid_y`**。主机函数 `Matmul()`（`src/ndarray_backend_cuda.cu:513-515`）原写法为 `grid_x = (M + TILE - 1) / TILE; grid_y = (P + TILE - 1) / TILE;`。一旦在核函数内令 `blockIdx.x` 覆盖列 `P`、`blockIdx.y` 覆盖行 `M`，主机侧必须同步互换为 `grid_x = (P + TILE - 1) / TILE; grid_y = (M + TILE - 1) / TILE;`，否则所有非方阵（$M \neq P$）都会发生输出列截断或越界。
</callout>

### Bank Conflict 与 SM 占用率

把 `TILE` 升至 16/32 并解决合并访存后，距离 cuBLAS 级吞吐仍有两道关键微架构门槛：

- **Shared Memory Bank Conflict（存储体冲突）**：GPU 片上共享内存物理上被划分为 **32 个独立 Bank**，每个 Bank 宽 **4 字节**（恰好 1 个 `float32`），连续 32 个 `float32` 按模 32 轮询落在 Bank `0..31`。当一个 Warp 内 32 个线程同时按行读取 `tile[ty][0..31]` 时，分别命中 32 个不同 Bank，单周期并行返回；但若同时按列读取 `tile[0..31][tx]`（步长为 32），32 个请求全部撞进同一个 Bank，触发 **32-way Bank Conflict**，延迟直接放大 32 倍！工业界零算力解法是经典的**列宽 +1 填充技巧**：将声明改为 `__shared__ float tile[TILE][TILE + 1];`（仅多占约 3% 片上空间），相邻行的同一列便自动错开 1 个 Bank，彻底消除列访存冲突。
- **SM Occupancy（占用率）与延迟隐藏**：每个 SM 的寄存器文件（如 64K 个 32-bit 寄存器）与 Shared Memory 总量（如 48–228 KB）均有硬上限。每个线程申请的私有寄存器（Register Tiling 微块 $V \times V$）越多、或每个 Block 占用的 Shared Memory（`TILE`）越大，单个 SM 上能同时驻留的活跃 Warp 数（**Occupancy**）就越低。一旦活跃 Warp 过少，当某 Warp 因等待 HBM 访存或长延迟指令停顿时，SM 调度器无足够就绪 Warp 可切换以隐藏延迟，实测吞吐反而下跌——因此 `TILE` 与微块尺寸 $V$ 绝非越大越好，而是存在一个寄存器、共享内存与延迟隐藏三方制衡的 **Sweet Spot**（常见为 `TILE=16/32` 配合 $V=4/8$）。

## 规约内核与并行树归约

查看 `ndarray_backend_cuda.cu`（L522–573），当前的 `ReduceMaxKernel` 与 `ReduceSumKernel` 采用最简策略：每个输出元素分配 **1 个 CUDA 线程**，由该线程用串行 `for (size_t i = 0; i < reduce_size; i++)` 扫完一整段规约数据。

算一笔并行度账就能看出它的适用边界：如果对 `(1000, 10)` 按 `axis=1` 做 `Softmax` 规约，`out->size = 1000` 而 `reduce_size = 10`，启动 1000 个线程表现还算合理；但如果对一个包含 1000 万元素的张量求全局标量总和 `x.sum()`（`out->size = 1, reduce_size = 10^7`），整个拥有上万个 CUDA Core 的 GPU 上**只有 1 个线程在干活，其余 99.99% 的算力全部闲置**！

生产框架（如 CUB / PyTorch / Triton）的标准解法是两级并行规约：先让一个 Block 内 256 个线程并行加载并在 Shared Memory 中做 $O(\log_2 B)$ 步**树形折叠（Tree Reduction）**，最后 32 个线程内直接使用无共享内存、无同步屏障的 **Warp Shuffle 原语（`__shfl_down_sync`）** 5 步收口，将大规约延迟从 $O(N)$ 压低到 $O(N / P + \log P)$。

## 小结

- `ndarray_backend_numpy.py` 以 117 行确立了全部 26 个公共 ABI 符号（加 1 个模块属性）的黄金参考语义，是校验 C++/CUDA 正确性的基线。
- CPU 后端靠 256B 对齐 `AlignedArray`、里程表式多维跨步迭代 `HasNextOffset` 以及 `__restrict__` + `__builtin_assume_aligned(32)` 解锁 AVX2 向量化（把 `AlignedDot` 的 `i-j-k` 改为 `i-k-j` 还可进一步实现纯连续 8-wide FMA）。
- CUDA 后端以 `CudaArray` RAII、按值传递的定长 `CudaVec` 与 `py::capsule` 管理跨设备生命周期，并用无状态取模/整除并行反算跨步偏移。
- 审计仓库 `MatmulKernel` 定位出三大缺陷（缺失行列越界保护、`TILE=4` 半 Warp 闲置、`threadIdx.x` 映行非合并访存），修复时须同步互换主机 `grid_x`/`grid_y`，并兼顾 Shared Memory Bank Conflict（`TILE+1` 填充）与 SM Occupancy 平衡。
