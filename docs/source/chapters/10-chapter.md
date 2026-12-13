# 参考

```{contents} 本页目录
:depth: 2
:local: true
```

## 课程与仓库主线

- **CMU 10-714: Deep Learning Systems — Algorithms and Implementation**（Tianqi Chen & Zico Kolter）：本仓库 Needle 架构、作业分层（HW0–HW4）与 Strided NDArray/Autograd 设计的原始课程体系（[dlsyscourse.org](https://dlsyscourse.org/)）。
- **仓库源码**：[fangpin/dl-framework](https://github.com/fangpin/dl-framework)

## 自动微分与框架架构

- Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). [*Automatic Differentiation in Machine Learning: a Survey*](https://arxiv.org/abs/1502.05767). JMLR（系统综述前向/反向模式 AD、计算图与高阶导数）。
- Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). [*Training Deep Nets with Sublinear Memory Cost*](https://arxiv.org/abs/1604.06174)（Activation Checkpointing / Rematerialization 经典论文）。
- Paszke, A. et al. (2019). [*PyTorch: An Imperative Style, High-Performance Deep Learning Library*](https://arxiv.org/abs/1912.01703). NeurIPS（阐述动态图、C++ 调度器、`TensorIterator` 与显存池设计）。
- Ansel, J. et al. (2024). [*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*](https://dl.acm.org/doi/10.1145/3620665.3640366). ASPLOS（解释 TorchDynamo、AOTAutograd 与 TorchInductor 演进）。
- Bradbury, J. et al. (2018). [*JAX: Composable Transformations of Python+NumPy Programs*](https://github.com/jax-ml/jax)（函数式 JVP/VJP 变换与 XLA 编译范式）。
- Hotz, G. et al. [*tinygrad*](https://github.com/tinygrad/tinygrad)（极简 `ShapeTracker` 与延迟编译融合框架参考）。

## 优化器与归一化论文

- Glorot, X., & Bengio, Y. (2010). [*Understanding the difficulty of training deep feedforward neural networks*](https://proceedings.mlr.press/v9/glorot10a.html). AISTATS（Xavier 初始化）。
- He, K. et al. (2015). [*Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*](https://arxiv.org/abs/1502.01852). ICCV（Kaiming 初始化）。
- Ioffe, S., & Szegedy, C. (2015). [*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*](https://arxiv.org/abs/1502.03167). ICML；Ba, J. L. et al. (2016). [*Layer Normalization*](https://arxiv.org/abs/1607.06450)；Zhang, B., & Sennrich, R. (2019). [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467)（BatchNorm、LayerNorm 与 RMSNorm）。
- Kingma, D. P., & Ba, J. (2015). [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980). ICLR；Loshchilov, I., & Hutter, F. (2019). [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). ICLR（Adam 与 AdamW）。

## 高性能计算与内核优化

- Williams, S., Waterman, A., & Patterson, D. (2009). [*Roofline: An Insightful Visual Performance Model for Multicore Architectures*](https://dl.acm.org/doi/10.1145/1498765.1498785). CACM（算术强度与 Roofline 模型）。
- Goto, K., & van de Geijn, R. A. (2008). [*Anatomy of High-Performance Matrix Multiplication*](https://dl.acm.org/doi/10.1145/1356052.1356053). ACM TOMS（CPU 分块、打包与 L1/寄存器微内核的奠基论文）。
- Boehm, S. (2022). [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog*](https://siboehm.com/articles/22/CUDA-MMM)（从朴素 CUDA GEMM 逐步优化至合并访存、Shared Memory、1D/2D Register Tiling 与向量化读写）。
- NVIDIA [*CUDA C++ Programming Guide*](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) & Mark Harris, [*Optimizing Parallel Reduction in CUDA*](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)（Warp 调度、Shared Memory Bank Conflict 与 Warp Shuffle 规约）。
