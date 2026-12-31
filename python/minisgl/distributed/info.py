from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DistributedInfo:  # should not export from here
    """
    TP 元信息, frozen表示不可修改
    """
    rank: int
    size: int

    def __post_init__(self):
        assert 0 <= self.rank < self.size

    def is_primary(self) -> bool:
        return self.rank == 0


"""
它是“当前 Python 进程”的 TP 信息。
每个 spawned scheduler 子进程都有自己的 _TP_INFO 副本。
"""
_TP_INFO: DistributedInfo | None = None


def set_tp_info(rank: int, size: int) -> None:
    """
    整个进程只能设置一次

    重复设置会报错
    
    防止一个进程意外切换 TP rank 或 TP size
    """
    global _TP_INFO
    if _TP_INFO is not None:
        raise RuntimeError("TP info has been set")
    _TP_INFO = DistributedInfo(rank, size)


def get_tp_info() -> DistributedInfo:
    """
    所有模型结构、权重加载、KV cache、attention 层都依赖它
    """
    if _TP_INFO is None:
        raise RuntimeError("TP info has not been set")
    return _TP_INFO


def try_get_tp_info() -> DistributedInfo | None:
    return _TP_INFO


__all__ = ["DistributedInfo", "set_tp_info", "get_tp_info", "try_get_tp_info"]
