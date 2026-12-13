# 为什么从零写深度学习框架

```{contents} 本页目录
:depth: 2
:local: true
```

当 PyTorch 已经把自动求导、CUDA 算子调度与分布式训练封装成几行声明式代码时，为什么工程师与研究者仍然需要亲手从零拆解并实现一套深度学习框架？

核心原因只有一个：**深度学习框架的抽象层一直在泄漏**。训练中突然爆发的显存 OOM、一次看似无害的 `.transpose()` 引发的隐式整块拷贝、自定义算子在 GPU 上吞吐跌去一个数量级、或者优化器更新忘记断图导致计算图跨步膨胀——这些真实故障全部发生在 PyTorch API 之下。如果你只把 `loss.backward()` 当作黑盒，就无法区分瓶颈究竟卡在自动微分图构建、跨步内存布局、Host-Device 拷贝，还是底层 GEMM 的非合并访存。

`dl-framework`（内核代号 **Needle**，源自 CMU 10-714 Deep Learning Systems 课程体系）正是为穿透这层黑盒而设计的教学级框架。它摒弃了生产框架数百万行 C++ 调度器与兼容性包袱，用约 4,160 行（去注释空行约 2,900 行）精炼的 Python、C++ 与 CUDA 代码，把现代框架的五层骨架完整摆在台面上：**反向模式自动微分引擎 → 可微算子与伴随库 → Strided NDArray 视图层 → 原生 CPU/CUDA 算力内核 → 神经网络模块、优化器与数据管线**。

<callout emoji="📌">
**全书阅读约定与边界声明**：本文面向已能阅读 Python、熟悉 PyTorch 基本用法与线性代数/微积分基础的工程师与研究者。全书所有代码摘录、文件路径与行号均严格对应 `fangpin/dl-framework` 仓库真实源码；对于仓库中尚未实现的 HW4 桩接口（Stub）、README 描述超前于实现的部分以及源码中的真实缺陷，正文都会显式标出并给出修复方案，绝不把未实现能力写成既成事实。
</callout>

## 怎样沿着本文读到可验证实现

阅读本文建议沿两条主线并行推进：一条是**数学与内存账本线**（形状推导、VJP 伴随公式、步长寻址、算术强度与缓存命中）；另一条是**源码与实证线**（逐层对照 `python/needle/` 与 `src/` 下的具体实现，定位边界条件与缺陷）。每学完一章，你都应当能产出对应的可验证证据。

| **阅读目标** | **核心章节** | **应该产出的可验证证据** |
|-|-|-|
| 建立系统心智模型与数学前置 | 第 1～2 章（架构边界、VJP、跨步内存、算术强度、pybind11 构建） | 画出五层依赖关系；解释为何选反向模式 AD 与 Activation Checkpointing；手算三维张量步长与 GEMM 算术强度 |
| 掌握动态计算图与可微算子契约 | 第 3～4 章（`autograd.py` 引擎、`ops/` 算子库与数值稳定） | 手推扇出 DAG 逆拓扑梯度汇聚；验证 `BroadcastTo`/`Summation` 对偶与 `LogSumExp` 防溢出；用数值梯度检验定位 `LogSoftmax.gradient` 缺陷 |
| 打通零拷贝视图到 C++/CUDA 算力内核 | 第 5～6 章（`NDArray`、26/27 符号 ABI、C++ AVX2 与 CUDA 共享内存） | 推导 4D 分块打包步长；分析 CPU `AlignedDot` 对齐向量化；诊断并修复 CUDA `MatmulKernel` 越界、半 Warp、非合并访存与 `grid_x`/`grid_y` 错配 |
| 串起神经网络、优化器与端到端训练 | 第 7～8 章（`nn/`、`init/`、`optim.py`、`data/` 与 `apps/`） | 从方差守恒推导 Xavier/Kaiming；走查 `BatchNorm1d` `.data` 断图与 Adam 偏差修正；写出单步训练全链路形状、显存、FLOPs 与内核调用账本 |
| 向生产框架演进并完成仓库实战修复 | 第 9～10 章（PyTorch/Tinygrad 横向对比、13 项真 Bug 清单与 HW4 扩展） | 在本地修复全部 13 处已知代码缺陷，补齐 `Conv`/`RNN`/`CUDA ScalarSetitem` 并通过数值梯度检验与冒烟训练 |

## 源码地图与当前实现边界

在深入细节之前，先从鸟瞰视角看清整个仓库的五层纵向结构，以及连接上层 Python 与底层原生算力的**统一后端 ABI 契约**。

这套窄接口是 Needle 最核心的架构决策：公共核心 ABI 仅包含 **26 个可调用符号**（`Array` 存储类 + 25 个内核函数）。各后端只需实现这套契约（CPU 额外导出 `matmul_tiled` 共 27 符号，各后端模块属性差异详见第 5.1 节），上层的 `NDArray`、自动微分、`nn.Module` 与优化器就能无缝复用。

![飞书画板](../assets/images/whiteboard-325fea9effcaa3b2.svg)

仓库共 35 个文件（29 个核心源码文件：27 个 `.py` + 2 个 `.cc`/`.cu`；另含 2 个构建配置 `CMakeLists.txt`/`Makefile`、2 份 README、`.gitignore` 与 1 个预编译 Linux `.so`）。下表按架构分层给出完整源码地图，并如实标注当前实现状态与已知边界。

| **架构层级** | **源码路径** | **核心类 / 符号** | **真实实现状态与边界** |
|-|-|-|-|
| 构建与入口 | `CMakeLists.txt`、`Makefile`、`python/needle/__init__.py` | `ndarray_backend_cpu`、`ndarray_backend_cuda` | 已实现；但仓库误提交了预编译 Linux x86_64 Py3.11 `.so`，在 macOS/非 Py3.11 主机上会导致 `import needle` 立即失败（需先 `make clean && make lib`） |
| L1 原生后端 | `ndarray_backend_numpy.py`、`src/ndarray_backend_cpu.cc`、`src/ndarray_backend_cuda.cu` | `AlignedArray`、`MatmulTiled`、`CudaArray`、`CudaVec`、`MatmulKernel` | CPU（27 符号）/NumPy（26 符号）完整；CUDA（26 符号）缺 `ScalarSetitem`（`assert(false)`），且 `MatmulKernel` 含越界、半 Warp 与非合并访存缺陷 |
| L2 跨步张量 | `backend_selection.py`、`backend_numpy.py`、`backend_ndarray/ndarray.py` | `NEEDLE_BACKEND`、`BackendDevice`、`NDArray`、`stack`、`split` | `NEEDLE_BACKEND="np"` 已在真实模型上断裂；`nd` 后端的 `reduce_view_out` 不支持负 `axis`，`process_slice`/`__getitem__` 与 `broadcast_to` 存在缺陷；`flip`/`pad` 为桩 |
| L3 自动微分与算子 | `autograd.py`、`ops/ops_mathematic.py`、`ops/ops_logarithmic.py`、`ops/ops_tuple.py` | `Op`、`Value`、`Tensor`、`TensorTuple`、`find_topo_sort`、`LogSumExp` | `autograd.py` 错导 `cpu`；`LogSumExp`、`ReLU.gradient`、`Tanh.gradient` 在 `nd` 后端均会崩溃；`LogSoftmax.gradient` 漏求和；`Conv`/`Flip`/`Dilate`/`UnDilate` 为桩 |
| L4 模型、初始化与优化 | `nn/nn_basic.py`、`nn_conv.py`、`nn_sequence.py`、`init/*.py`、`optim.py` | `Module`、`Parameter`、`Linear`、`BatchNorm1d`、`LayerNorm1d`、`SGD`、`Adam` | `BatchNorm1d`/`LayerNorm1d` 跨秩 `broadcast_to` 在 `nd` 后端越界或静默损坏视图；`Dropout` 的 `bool` dtype 冲突；`nn.Conv`/`RNN`/`LSTM`/`Embedding` 与 `clip_grad_norm` 为桩 |
| L5 数据与应用 | `data/data_basic.py`、`data_transforms.py`、`datasets/*.py`、`apps/simple_ml.py`、`apps/mlp_resnet.py` | `Dataset`、`DataLoader`、`CIFAR10Dataset`、`MLPResNet`、`parse_mnist` | `datasets/__init__.py` 导入缺失的 `mnist_dataset` 与 `ptb_dataset`；`DataLoader` 不跨 epoch shuffle；`CIFAR10Dataset` 变换按通道错切 |

对照仓库的 `readme.md`，还需要明确划清**文档宣传与当前代码现实之间的三类差距**：

- **README 提及但仓库中完全不存在的功能**：`RMSprop` 优化器、`MSELoss` 损失函数、学习率调度器（LR Schedulers）、以及多进程并行加载的 `DataLoader`。
- **保留了完整接口签名但函数体抛出 `NotImplementedError` 的 HW4 桩代码**：算子层的 `Flip`、`Dilate`、`UnDilate`、`Conv`；`NDArray` 层的 `flip`、`pad`；CUDA 层的 `ScalarSetitem`；模块层的 `nn.Conv`、`Sigmoid`、`RNNCell`、`RNN`、`LSTMCell`、`LSTM`、`Embedding`；优化器层的 `SGD.clip_grad_norm`。
- **已实现但带有真实工程与运行时缺陷的路径**：主要集中在三类位置——① **构建与导入**（预编译 Linux x86_64 Py3.11 `.so` 阻断非匹配主机导入、`datasets/__init__.py` 缺失模块、`autograd.py` 的 `cpu` 导入错配）；② **后端与算子兼容**（`NEEDLE_BACKEND="np"` 已在真实模型上断裂、`reduce_view_out` 负轴与切片缺陷、`LogSumExp`/`ReLU`/`Tanh` 在 `nd` 后端崩溃、`LogSoftmax.gradient` 漏求和）；③ **模型层与 CUDA 内核**（`BatchNorm1d`/`LayerNorm1d` 跨秩广播、`Dropoutbool` dtype 冲突、CUDA `MatmulKernel` 越界与非合并访存）。本文将在各自归属章节拆解根因，并在第 9.2 节汇总为完整的 **13 项真实 Bug 修复清单**。
