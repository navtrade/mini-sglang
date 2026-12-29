from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import div_even

from .base import BaseOP


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism."""

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回的是每个tp的结果
        """
        return F.linear(x, self.weight, self.bias)


class LinearReplicated(_LinearTPImpl):
    """
    Linear layer where weights are replicated (not sharded) across all TP ranks.
    Each GPU holds the full weight matrix.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        super().__init__(
            full_isize=input_size,
            full_osize=output_size,
            local_isize=input_size,
            local_osize=output_size,
            has_bias=has_bias,
        )


class LinearColParallelMerged(_LinearTPImpl):
    """
    该类用于把多个输出投影合并成一个权重矩阵。例如 MLP 的：
    gate_proj、up_proj原来是两个独立的线性层：
    gate = x @ W_gate.T
    up = x @ W_up.T
    现在合并成：gate_up = x @ W_gate_up.T，其中W_gate_up将W_gate和W_up按行拼起来
    """
    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # check that all output sizes are divisible by tp_size
        tp_info = get_tp_info()
        # 计算每个rand的局部输出大小
        # TP=2，output_sizes=[4096, 4096]，tp_output_sizes=[2048, 2048]
        tp_output_sizes = [div_even(size, tp_info.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


class LinearQKVMerged(_LinearTPImpl):
    """
    q_proj、k_proj、v_proj 三个投影，合并成一个 qkv_proj
    当前 TP rank 只保存合并权重的一部分[local_Q heads, local_K heads, local_V heads]

    原来三个投影：
    q = x @ Wq.T
    k = x @ Wk.T
    v = x @ Wv.T

    Q/K/V 的合并矩阵是：W_qkv = [Wq; Wk; Wv]，按行拼接

    合并后的线性运算：qkv = x @ W_qkv.T，展开qkv = [q, k, v]
    """
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()

        local_num_qo = div_even(num_qo_heads, tp_info.size)
        # allow_replicate,支持GQA/MQA,如num_kv_heads=2，TP=8，kv会被复制到多个rank
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)


class LinearOProj(_LinearTPImpl):
    """
    这就是 Row Parallel/输入维度分片的标准模式：
        每 rank 只处理输入的一部分
        各 rank 输出部分和
        all_reduce 求和得到完整输出

    local_isize: 输入按tp切分了
    local_osize: 输出是完整shape

    如：input_size=4096，output_size=4096，TP=4
    当前rank: local_input_size=1024, local_output_size=4096, weight.shape=[4096, 1024]
    """

    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, tp_info.size)
        local_osize = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1:
            # 跨rank求和，y_global = y_rank0 + y_rank1 + ... + y_rankN
            y = self._comm.all_reduce(y)
        return y


class LinearRowParallel(_LinearTPImpl):
    """
    普通行并行，与LinearOProj相同，主要区别是语义/用途
    LinearOProj：Attention 输出投影
    LinearRowParallel：一般的 Row Parallel 层，典型用于 MLP 的 down_proj
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()
        local_input_size = div_even(input_size, tp_info.size)
        local_output_size = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(input_size, output_size, local_input_size, local_output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y
