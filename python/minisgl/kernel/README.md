底层高性能算子层。

它主要包含三类实现：

1. Python 包装层
负责调用 CUDA/C++ 或 Triton kernel，并处理 Tensor 类型、模板参数、JIT 编译等。

2. C++/CUDA kernel
真正执行高性能运算的底层实现，包括：

- embedding indexing
- KV cache 写入
- NCCL通信
- radix key 比较
- TensorMatcher 测试

3. Triton kernel
用 Triton 实现 MoE GEMM 和 MoE top-k reduce。