from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Tuple

from .utils import KernelConfig, load_jit, make_cpp_args

if TYPE_CHECKING:
    import torch
    from tvm_ffi import Module

DEFAULT_INDEX_KERNEL_CONFIG = KernelConfig(num_threads=128, max_occupancy=1, use_pdl=False)


@functools.cache
def _jit_index_module(
    element_size: int,
    *,
    num_splits: int = 1,
    config: KernelConfig = DEFAULT_INDEX_KERNEL_CONFIG,
) -> Module:
    args = make_cpp_args(element_size, num_splits, *config)
    return load_jit(
        "index",
        *args,
        cuda_files=["index.cu"],
        cuda_wrappers=[("launch", f"IndexKernel<{args}>::run")],
    )


def indexing(
    weights: torch.Tensor,
    indices: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    vocab_range: Tuple[int, int] | None = None,  # (start, length)
) -> torch.Tensor:
    """
    weights: emb权重矩阵
    indices: 全局token ID
    vocab_range: 表示当前 TP rank 管理的全局 vocab 区间   
        start = 本 rank 的全局 vocab 起点
        length = 本 rank 管理的 vocab 数量
    """
    if output is None:
        output = weights.new_empty(indices.shape[0], weights.shape[1])

    """
    表示一行 embedding 的字节数    
    embedding_dim = 4096, dtype = bfloat16
    element_size = 4096 * 2 = 8192 bytes

    kernel 会根据一行大小决定每个 embedding 是否需要多个 warp 协作,原因是：
        embedding 行很大
        一个 warp 只有 32 个线程
        直接复制整行可能效率低
        多个 warp 分段复制同一行，可以提高吞吐
    num_splits=4,表示 4 个 warp 分别复制一行 embedding 的不同段
    """
    element_size = weights.shape[1] * weights.element_size()
    if element_size % 2048 == 0:
        num_splits = 4
    elif element_size % 1024 == 0:
        num_splits = 2
    else:
        num_splits = 1

    # JIT 模块缓存,相同的element_size/num_splits/KernelConfig只编译一次
    # 之后再次调用直接复用已编译模块
    module = _jit_index_module(element_size, num_splits=num_splits)
    module.launch(weights, indices, output, vocab_range)
    return output
