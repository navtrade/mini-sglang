from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    import torch
    from minisgl.core import Batch


@dataclass
class BaseAttnMetadata(ABC):
    """
    每个具体后端都有自己的 metadata
    """
    @abstractmethod
    def get_last_indices(self, bs: int) -> torch.Tensor: ...
    """
    它返回每个 request 在 flattened Q 序列中的最后一个 Q token位置。
    例如 prefill batch 中：    
        request 0: 4 个 Q token
        request 1: 3 个 Q token
        request 2: 5 个 Q token
    flatten后：
        [req0 token0, req0 token1, req0 token2, req0 token3,
         req1 token0, req1 token1, req1 token2,
         req2 token0, ...]
    最后一个位置是：[3, 6, 11]，
        LMHead 在 prefill 时会用这个索引只取每个 request 的最后一个 token logits。
    """


class BaseAttnBackend(ABC):
    @abstractmethod
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor: ...

    @abstractmethod
    def prepare_metadata(self, batch: Batch) -> None: ...

    @abstractmethod
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None: ...
    """初始化静态 capture buffer"""

    @abstractmethod
    def prepare_for_capture(self, batch: Batch) -> None: ...
    """为 CUDA Graph capture 设置静态 metadata"""

    @abstractmethod
    def prepare_for_replay(self, batch: Batch) -> None: ...
    """把动态 batch metadata 复制到静态 capture buffer"""


class HybridBackend(BaseAttnBackend):
    """只是一个调度器，不是具体实现"""
    def __init__(
        self,
        prefill_backend: BaseAttnBackend,
        decode_backend: BaseAttnBackend,
    ) -> None:
        self.prefill_backend = prefill_backend
        self.decode_backend = decode_backend

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.forward(q, k, v, layer_id, batch)

    def prepare_metadata(self, batch: Batch) -> None:
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.prepare_metadata(batch)

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        self.decode_backend.init_capture_graph(max_seq_len, bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        self.decode_backend.prepare_for_capture(batch)

    def prepare_for_replay(self, batch: Batch) -> None:
        self.decode_backend.prepare_for_replay(batch)
