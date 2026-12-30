from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .utils import deserialize_type, serialize_type


@dataclass
class BaseFrontendMsg:
    @staticmethod
    def encoder(msg: BaseFrontendMsg) -> Dict:
        return serialize_type(msg)

    @staticmethod
    def decoder(json: Dict) -> BaseFrontendMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchFrontendMsg(BaseFrontendMsg):
    """
    用于一次返回多个 UserReply
    
    例如一次反分词多个请求，然后可以批量发送
    """
    data: List[BaseFrontendMsg]


@dataclass
class UserReply(BaseFrontendMsg):
    """
    这是流式生成的最终输出消息

    字段含义：
        uid：对应请求
        incremental_output：本次新增的文本
        finished：该请求是否已经完成

    流式输出时，每个 token 或每个可安全输出的文本片段都会产生一个 UserReply

    Frontend 根据 uid 将这些回复路由到对应的 HTTP 流式请求
    """
    uid: int
    incremental_output: str
    finished: bool
