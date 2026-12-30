from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseTokenizerMsg:
    @staticmethod
    def encoder(msg: BaseTokenizerMsg) -> Dict:
        return serialize_type(msg)

    @staticmethod
    def decoder(json: Dict) -> BaseTokenizerMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchTokenizerMsg(BaseTokenizerMsg):
    data: List[BaseTokenizerMsg]


@dataclass
class DetokenizeMsg(BaseTokenizerMsg):
    """
    这是 Scheduler 发给 Tokenizer Server 的生成结果。

    字段含义：
        uid：对应请求
        next_token：本轮生成出的 token ID
        finished：该请求是否结束
    
    Scheduler 每次生成一个 token，就产生一个 DetokenizeMsg
    """
    uid: int
    next_token: int
    finished: bool


@dataclass
class TokenizeMsg(BaseTokenizerMsg):
    """
    这是 API Frontend 发给 Tokenizer Server 的请求

    字段含义：
        uid：请求 ID
        text：普通字符串 prompt 或 OpenAI chat messages 列表
        sampling_params：采样参数

    chat message示例：
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]

    Tokenizer Server 的 TokenizeManager 会对这种列表调用：
        tokenizer.apply_chat_template(
            msg.text,
            tokenize=False,
            add_generation_prompt=True,
        )
    然后再 encode 成 token ID
    """
    uid: int
    text: str | List[Dict[str, str]]
    sampling_params: SamplingParams


@dataclass
class AbortMsg(BaseTokenizerMsg):
    """
    Frontend 发给 Tokenizer Server 的取消请求

    Tokenizer Server 收到后会把它转换成：AbortBackendMsg，然后发送给 Scheduler
    """
    uid: int
