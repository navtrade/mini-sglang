from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseBackendMsg:
    def encoder(self) -> Dict:
        """把当前对象转换成可传输字典"""
        return serialize_type(self)

    @staticmethod
    def decoder(json: Dict) -> BaseBackendMsg:
        """根据 __type__ 字段恢复具体类型"""
        return deserialize_type(globals(), json)


@dataclass
class BatchBackendMsg(BaseBackendMsg):
    """用于一次发送多个后端消息"""
    data: List[BaseBackendMsg]


@dataclass
class ExitMsg(BaseBackendMsg):
    """
    空消息，用于通知 Scheduler/Backend退出

    它没有字段，只通过类型名 ExitMsg 区分
    """
    pass


@dataclass
class UserMsg(BaseBackendMsg):
    """
    uid：用户请求唯一 ID
    input_ids：提示词经过 tokenizer 后的 token ID
    sampling_params：采样参数，例如 temperature、top_p、max_tokens 等
    """
    uid: int
    input_ids: torch.Tensor  # CPU 1D int32 tensor
    sampling_params: SamplingParams


@dataclass
class AbortBackendMsg(BaseBackendMsg):
    """
    用于取消某个请求

    Frontend 收到用户取消/断开连接后：
        发送 AbortMsg(uid)
        Tokenizer Server 把它转换成 AbortBackendMsg(uid)
        Scheduler 收到后取消对应请求
    """
    uid: int
