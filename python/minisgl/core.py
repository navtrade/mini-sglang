from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal

import torch

if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend, BaseAttnMetadata
    from minisgl.kvcache import BaseCacheHandle, BaseKVCachePool
    from minisgl.moe import BaseMoeBackend


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024

    @property
    def is_greedy(self) -> bool:
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0


@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor  # cpu tensor
    table_idx: int          # 在page_table中的索引
    cached_len: int         # 已经计算并写入 KV Cache 的 token 数
    output_len: int         # 最大生成 token 数
    uid: int
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle   # KV Cache handle

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu

        # device_len，当前需要处理到的序列长度
        self.device_len = len(self.input_ids)

        # max_device_len，输入长度 + 最大生成长度
        self.max_device_len = len(self.input_ids) + self.output_len
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        """
        本次 attention 需要新增多少token数
        """
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        """
        前向完成一个新 token 后：        
            旧 device_len 现在已经缓存
            device_len 增加 1
        """
        self.cached_len = self.device_len
        self.device_len += 1

    def append_host(self, next_token: torch.Tensor) -> None:
        self.input_ids = torch.cat([self.input_ids, next_token])

    @property
    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


@dataclass
class Batch:
    """
    一次前向推理要同时处理的若干请求,
    它主要是调度器、模型前向、Attention 后端之间共享的批次描述对象。
    """

    # 本批次的请求列表，不包括padded和dummy的
    reqs: List[Req]

    # 表示当前批次属于哪一种推理阶段
    # P通常一次计算多个新 token， D每次只生成一个新token
    phase: Literal["prefill", "decode"]

    # these fields should be set by scheduler
    # init=False 表示它们不能通过构造函数直接传入，
    # 必须由后续调度器、CUDA Graph runner 等代码设置
    input_ids: torch.Tensor = field(init=False)
    positions: torch.Tensor = field(init=False)
    out_loc: torch.Tensor = field(init=False)   # 当前 token 的 KV 应写到物理 cache 的哪个位置
    padded_reqs: List[Req] = field(init=False)  # 用于 CUDA Graph 的填充请求列表,向上填充到下个batch_size

    # this field should be set by attention backend
    # 不同 Attention 后端需要不同信息，Attention 后端会在调度器准备 batch 时调用
    # Attention forward 时会读取它。
    # 如FlashAttention / FlashInfer / TRT-LLM 的专用布局
    attn_metadata: BaseAttnMetadata = field(init=False)

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)


@dataclass
class Context:
    """
    全局当前推理状态，这样模型层可以直接：
        ctx = get_global_ctx()
        ctx.attn_backend.forward(..., ctx.batch)
        不需要把 batch 层层传到模型每个 layer
    """
    page_size: int
    # NOTE: this table always treat page_size = 1
    page_table: torch.Tensor = field(init=False)
    attn_backend: BaseAttnBackend = field(init=False)
    moe_backend: BaseMoeBackend = field(init=False)
    kv_cache: BaseKVCachePool = field(init=False)
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        """当前活动batch"""
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: Batch):
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch
            yield
        finally:
            self._batch = None  # forward 完成后清空


_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX
