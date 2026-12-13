# 数据管线与训练闭环

```{contents} 本页目录
:depth: 2
:local: true
```

所有核心组件就位后，第 8 章把数据加载器、模型、自动微分、底层 C++/CUDA 内核和优化器全部拧成一股绳，追踪一次真实的 mini-batch 迭代如何在整个 5 层架构中完整流转。

## 数据加载、增强与缺陷

`python/needle/data/` 复刻了 PyTorch 的 `Dataset` + `Transform` + `DataLoader` 三件套：

- **`Dataset`（`data_basic.py:8-30`）**：约定 `__len__`、`__getitem__` 与链式执行 `apply_transforms`；内置 `NDArrayDataset`（支持按行索引多组数组）与 `CIFAR10Dataset`（解析 5 个 pickle batch 共 50,000 张 `32×32` 彩色图，像素除 255 归一化并 reshape 为 `(N, 3, 32, 32)`）。
- **`DataLoader`（`data_basic.py:33-89`）**：按 `batch_size` 用 `np.array_split` 预切样本下标桶 `self.ordering`；迭代时 `__next__` 取出当前桶样本，按字段维度 `np.stack` 堆叠并包装成 `Tensor` 列表返回。
- **数据增强（`data_transforms.py`）**：`RandomFlipHorizontal(p)` 按概率 `p` 对 `H×W×C` 图像做水平切片反转 `img[:, ::-1, :]`；`RandomCrop(padding=3)` 在高宽两维零填充后随机平移 `shift_x, shift_y ∈ [-p, p]` 裁剪回原尺寸。

```python
class DataLoader:
    def __init__(self, dataset: Dataset, batch_size: Optional[int] = 1, shuffle: bool = False):
        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = batch_size
        if not self.shuffle:
            self.ordering = np.array_split(
                np.arange(len(dataset)), range(batch_size, len(dataset), batch_size)
            )
        else:
            # BUG: 仅在 __init__ 乱序一次，__iter__ 未重新打乱
            self.ordering = np.array_split(
                np.random.permutation(len(self.dataset)),
                range(self.batch_size, len(self.dataset), self.batch_size),
            )

    def __iter__(self):
        self.idx = -1
        return self

    def __next__(self):
        self.idx += 1
        if self.idx >= len(self.ordering):
            self.idx = -1
            raise StopIteration
        samples = [self.dataset[i] for i in self.ordering[self.idx]]
        return [
            Tensor(np.stack([samples[i][j] for i in range(len(samples))]))
            for j in range(len(samples[0]))
        ]
```

审计 `data/` 目录时发现了**三处直接影响可用性的真实缺陷**：

1. **`datasets/__init__.py` 导入了仓库中不存在的模块**：文件第 1 行和第 4 行分别写了 `from .mnist_dataset import *` 与 `from .ptb_dataset import *`，但目录内仅有 `ndarray_dataset.py` 和 `cifar10_dataset.py`！这导致直接执行 `import needle` 时会在导入链末尾立即抛出 `ModuleNotFoundError`。
2. **`DataLoader` 的 `shuffle=True` 只在 `__init__` 乱序一次**（L57–65）：`__iter__`（L67–69）仅仅把游标重置为 `self.idx = -1`，没有重新调用 `np.random.permutation`！结果多 epoch 训练时每个 epoch 看到的批次顺序一模一样，削弱了随机梯度下降的正则化效果。
3. **`CIFAR10Dataset.__getitem__` 的 NCHW 维度错配（L45–55）**：`self.X` 存成 `(N, 3, 32, 32)`，当传入单个整数 `index` 且开启 `transforms` 时，`[self.apply_transforms(img) for img in self.X[index]]` 把单张图拆成了 3 个 2D 通道 `(32, 32)` 分别送给期待 3D `(H, W, C)` 的 `RandomFlipHorizontal` / `RandomCrop`，直接触发索引越界或解包报错！正确做法是将图像存为 `(N, 32, 32, 3)` 变换后再按需转置，或区分标量索引与切片索引。

## 单步训练全栈走查

### 五层调用链路追踪

为了把前面七章全部连点成面，下面以 `MLPResNet`（`batch_size=100, dim=784, hidden_dim=100, num_classes=10`）在一次 mini-batch 上执行 `Adam` 训练为例，追踪数据从磁盘样本一路穿透到 C++/CUDA 内核再回写 `Parameter.cached_data` 的完整闭环：

![飞书画板](../assets/images/whiteboard-082f6cd1b7d7a118.svg)

对照上图，给出单步训练中关键算子的**张量形状、自动微分图边与底层 26/27 符号 ABI 内核调用账本**：

| **阶段** | **高层操作 / 模块** | **输出形状变化** | **触发的 L2 视图与 L1 原生内核调用** |
|-|-|-|-|
| 1. 采样 | `DataLoader.__next__` | `X:(100,784)`, `y:(100,)` | `Array(78400)` + `from_numpy` 拷入设备内存 |
| 2. 前向 | `Linear(784, 100)` | `(100,784)→(100,100)` | `matmul`（因 100 非 8 倍数走朴素 `matmul`；若 B=128, H=128 则走 `as_strided→compact→matmul_tiled`）+ `bias.broadcast_to→compact→ewise_add` |
| 2. 前向 | `BatchNorm1d(100)` | `(100,100)→(100,100)` | `permute((1,0))→compact→reduce_sum` 算批均值方差；用 `.data` 脱图更新 `running_mean/var`；广播归一化 |
| 2. 前向 | `ReLU` + `Residual` | `(100,100)→(100,100)` | `scalar_maximum(0)`；跳连 `fn(x) + x` 在 DAG 中创建扇出节点并调用 `ewise_add` |
| 2. 前向 | `SoftmaxLoss` | `(100,10)→(1,)` | `reduce_max`（max-shift）→ `ewise_exp` → `reduce_sum` → `ewise_log`；与 one-hot 掩码相减后求批平均 |
| 3. 反向 | `loss.backward()` | 每个 `p.grad` 同 `p.shape` | `find_topo_sort` 逆拓扑扫描：每个 `MatMul` 触发 2 次 `permute→compact→matmul`；`BroadcastTo` 触发 `reduce_sum`；`Residual` 扇出处 `sum_node_list` 相加 |
| 4. 更新 | `Adam.step()` + `reset_grad()` | 原地替换 `p.cached_data` | 读 `p.grad.data` 算 $m_t, v_t$（`scalar_mul`/`ewise_add`/`scalar_power`）；`p.data = ...` 断图替换存储；`p.grad = None` 触发 GC 回收本步全图 |

<callout emoji="📌">
**端到端运行前提**：上述 `nd` 后端全栈走查以“已应用第 9.2 节的运行时修复”为前提。原始仓库直接运行 `MLPResNet` 会先后在预编译 `.so`、模块导入、`BatchNorm1d` 广播、`ReLU`/`Dropout` 与 `LogSumExp` 等处中断；按清单修复后整条链路即可完整跑通。
</callout>

### 单步显存与 FLOPs 账本

以默认 `MLPResNet(dim=784, hidden_dim=100, num_blocks=3, num_classes=10)`、`batch_size=100`、FP32 计，拆解一次完整迭代的内存与算力开销：

| **账本项** | **精确计算式** | **单步开销与工程洞察** |
|-|-|-|
| 可训练参数量 | Stem $784\times 100+100$ + 3 块 $3\times(100\times 50+50+100+50\times 100+100+200)$ + Head $100\times 10+10$ | 总计 **110,860 参数**（FP32 仅 **443.4 KB**）；其中首层 Stem 独吞 **70.8%** 参数 |
| 梯度与 Adam 状态 | `p.grad` + 一阶矩 `m` + 二阶矩 `v`（共 $3\times$ 参数） | **1.33 MB**；加上权重本身常驻静态内存合计约 **1.77 MB**（不含 `running_mean/var` 约 1.8 KB） |
| 峰值动态激活与图缓存 | 输入 314 KB + Stem 80 KB + 3 块残差前向中间激活 \~1.4 MB + Needle 全节点 `.grad` 与 `compact()` 临时缓冲 | 单步峰值活张量约 **4～6 MB**（已是模型参数本体的 \~10 倍！）；随 `batch_size` 线性放大 |
| 单步矩阵乘 FLOPs | 前向：Stem $2\cdot 100\cdot 784\cdot 100 = 15.68\text{M}$ + 3 块 $6\cdot(2\cdot 100\cdot 100\cdot 50) = 6.00\text{M}$ + Head $0.20\text{M}$ | 前向 **21.88 MFLOPs** + 反向（约 $2\times$）**43.76 MFLOPs** = 单步总计约 **65.6 MFLOPs**（Stem 占 71.7% 算力） |

## 训练入口脚本解析

仓库 `apps/` 目录下放着两份层进式训练脚本，清晰展示了“裸自动微分引擎”到“完整模块化框架”的抽象跃迁：

- **`apps/simple_ml.py`（裸 Tensor 时代）**：内置手写的二进制 IDX 解析器 `parse_mnist`（用 `struct.unpack(">II", ...)` 解析大端魔数 `2051`/`2049` 与像素缓冲，归一化到 `float32`$[0, 1]$）；训练函数 `nn_epoch` 直接操作裸权重 `W1, W2`，手动执行 `z = ndl.relu(ndl.Tensor(x_batch).matmul(W1)).matmul(W2)`、非稳定版 `softmax_loss`、`loss.backward()`，再用 `W1 = ndl.Tensor(W1.realize_cached_data() - lr * W1.grad.realize_cached_data())` 手动断图更新权重。它证明了只要有第 3～4 章的 `autograd + ops`，就能跑通端到端训练。
- **`apps/mlp_resnet.py`（模块化框架时代）**：用 `nn.Sequential`、`nn.Residual`、`nn.Linear`、`nn.BatchNorm1d`、`nn.ReLU`、`nn.Dropout` 优雅拼装出 3 块 `ResidualBlock` 构成的 `MLPResNet`，再把 `resnet.parameters()` 交给 `ndl.optim.Adam`，在 `epoch()` 中依据 `opt is None` 自动切换 `model.eval()` / `model.train()`，呈现与 PyTorch 几乎一致的现代训练体验。（注：该脚本第 3 行有冗余的 `from python.needle import data`，第 9 行导入了仓库中尚未补齐的 `MNISTDataset`——可先用 `simple_ml.parse_mnist` + `NDArrayDataset` 替换直接跑通。）

```python
def ResidualBlock(dim, hidden_dim, norm=nn.BatchNorm1d, drop_prob=0.1):
    main = nn.Sequential(
        nn.Linear(dim, hidden_dim),
        norm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(drop_prob),
        nn.Linear(hidden_dim, dim),
        norm(dim),
    )
    return nn.Sequential(nn.Residual(main), nn.ReLU())

def MLPResNet(dim, hidden_dim=100, num_blocks=3, num_classes=10,
              norm=nn.BatchNorm1d, drop_prob=0.1):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(dim, hidden_dim),
        nn.ReLU(),
        *[ResidualBlock(hidden_dim, hidden_dim // 2, norm=norm, drop_prob=drop_prob)
          for _ in range(num_blocks)],
        nn.Linear(hidden_dim, num_classes),
    )

def epoch(dataloader, model, opt=None):
    np.random.seed(4)
    model.eval() if opt is None else model.train()
    loss_fn, total_loss, err_num = nn.SoftmaxLoss(), [], 0.0
    for x, y in dataloader:
        logits = model(x)
        loss = loss_fn(logits, y)
        total_loss.append(loss.numpy())
        err_num += np.sum(logits.numpy().argmax(axis=1) != y.numpy())
        if opt is not None:
            opt.reset_grad()
            loss.backward()
            opt.step()
    return err_num / len(dataloader.dataset), np.mean(total_loss)
```

## 5 分钟本地构建与冒烟测试

在动手改代码之前，先确保你能在本地 5 分钟内把 C++ 后端编出来并跑通第一个端到端训练闭环：

- **环境前置**：Python 3.9–3.12、`numpy`、`pybind11`（`pip install numpy pybind11`）、`cmake` 以及支持 C++11 的编译器（macOS `clang++` / Linux `g++`）。
- **务必先执行 `make clean`**：清理仓库自带的预编译 Linux x86_64 Py3.11 `.so`，避免在 macOS 或其他 Python 版本下抢先触发二进制导入错误（详见第 9.2 节 #1）。
- **CMake `CMP0146` 版本兼容提示**：`CMakeLists.txt:3` 为旧版 `FindCUDA` 设置了 `cmake_policy(SET CMP0146 OLD)`。在 CMake 3.27–3.31 上会产生废弃警告（不影响 CPU 编译）；在 **CMake 4.0+** 上旧策略已被移除会直接中断配置——纯 CPU 机器只需删除第 3 行及第 53 行起 `find_package(CUDA)` 块，或升级为 `cmake_minimum_required(VERSION 3.18)` + `enable_language(CUDA OPTIONAL)`。

```bash
# 1. 清理仓库自带的 Linux x86_64 Py3.11 预编译 .so（macOS/非 Py3.11 必做！）
make clean

# 2. 原地编译本机 C++ CPU 后端（有 NVIDIA CUDA Toolkit 时会自动同步编 CUDA 后端）
make lib

# 3. 验证本机扩展模块可直接加载
PYTHONPATH=python python3 -c "import needle.backend_ndarray.ndarray_backend_cpu as m; print(m.__device_name__, m.__tile_size__)"
```

完成第 9.2 节对应运行时修复后，运行下面这份 24 行零外部数据集依赖的合成数据冒烟脚本，应能看到 5 个 epoch 内交叉熵损失单调下降至 0.15 以下：

```python
import numpy as np
import needle as ndl
import needle.nn as nn
from needle.data import NDArrayDataset, DataLoader

# 前提：已按第 9.2 节修复导入、autograd cpu、reduce_view_out、LogSumExp 与 ReLU.gradient
np.random.seed(0)
X_np = np.random.randn(256, 16).astype(np.float32)
y_np = (X_np[:, 0] + 0.5 * X_np[:, 1] > 0).astype(np.int32)

loader = DataLoader(NDArrayDataset(X_np, y_np), batch_size=32, shuffle=True)
model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 2))
opt = ndl.optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.SoftmaxLoss()

for ep in range(1, 6):
    losses = []
    for xb, yb in loader:
        opt.reset_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        losses.append(float(loss.numpy()))
    print(f"epoch={ep} loss={np.mean(losses):.4f}")
```

## 小结

- `data/` 复刻了 `Dataset`/`Transform`/`DataLoader` 三件套，但需先修复 `datasets/__init__.py` 缺失模块、`DataLoader` 不跨 epoch shuffle 与 `CIFAR10Dataset` NCHW 变换错切三处缺陷。
- 全栈单步训练账本显示：即便在仅 11 万参数（443 KB）的 `MLPResNet` 上，动态激活、全节点 `.grad` 与 `compact()` 缓冲也使峰值内存达到 \~5 MB，而首层 Stem 独占 \~72% FLOPs。
- 通过 `make clean && make lib` 避开预编译 Linux `.so` 与 CMake `CMP0146` 兼容陷阱，再配合合成数据冒烟脚本，可在 5 分钟内验证从 `DataLoader` 到 `Adam.step()` 的完整闭环。
