from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, Generic, List, TypeAlias, TypeVar

import torch

_STATE_DICT: TypeAlias = Dict[str, torch.Tensor]


def _concat_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class BaseOP:
    """
    BaseOP 是所有算子的公共基类，主要提供：
        forward() 接口
        state_dict() 保存权重
        load_state_dict() 加载权重
    """
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...
    """
    注意 BaseOP 没有继承 ABC，所以 @abstractmethod 在这里
    不会强制子类实现，起的是文档/约定作用
    """

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        """
        递归收集权重，保存到result中返回

        result 参数用于跨层级累加，避免创建大量中间字典

        因为是深度递归，最终整个模型会得到一个扁平的

        {"embed_tokens.weight": ..., "layers.0.self_attn.q_proj.weight": ...}
        """
        result = result if result is not None else {}

        for name, param in self.__dict__.items():
            # 跳过私有属性
            if name.startswith("_"):
                continue
            # 是权重，加入result字典
            if isinstance(param, torch.Tensor):
                result[_concat_prefix(prefix, name)] = param
            # 是子模块，递归调用它的state_dict方法
            elif isinstance(param, BaseOP):
                param.state_dict(prefix=_concat_prefix(prefix, name), result=result)

        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        """
        _internal 标记用于区分"递归中的子调用"和"顶层调用"：
            子调用传 _internal=True，即使此时 state_dict 里还有剩余键也不报错（因为还可能属于别的兄弟分支）；
            只有最顶层（_internal=False）结束时检查残键，有剩余就抛 Unexpected keys 异常，保证严格匹配。
        """
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                # 取出权重，处理过的会从state_dict字典中移除
                item = state_dict.pop(_concat_prefix(prefix, name))
                assert isinstance(item, torch.Tensor)
                assert param.shape == item.shape and param.dtype == item.dtype
                # 直接用加载的张量替换原属性（原属性是占位/初始化张量）
                setattr(self, name, item)
            elif isinstance(param, BaseOP):
                param.load_state_dict(
                    state_dict, prefix=_concat_prefix(prefix, name), _internal=True
                )

        # 整个递归过程结束后，state_dict字典为空即表示权重完全被消费
        # 有剩余抛错
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")


class StateLessOP(BaseOP):
    """
    无参数算子，例如：AttentionLayer、RotaryEmbedding

    它的 state_dict() 永远返回空字典，load_state_dict() 也不接受任何权重
    """
    def __init__(self):
        super().__init__()

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        return result if result is not None else {}


T = TypeVar("T", bound=BaseOP)


class OPList(BaseOP, Generic[T]):
    """
    容器，用于保存一组相同类型的层：    
    self.layers = OPList([
        LlamaDecoderLayer(config, 0),
        LlamaDecoderLayer(config, 1),
    ])

    使用 0, 1, 2 等作为 prefix
    递归调用每个 op 的 state_dict()
    递归加载每个 op
    本身没有 forward()，模型要显式遍历：
    for layer in self.layers.op_list:
        x, residual = layer.forward(x, residual)
    """
    def __init__(self, ops: List[T]):
        super().__init__()
        self.op_list = ops

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        result = result if result is not None else {}
        for i, op in enumerate(self.op_list):
            op.state_dict(prefix=_concat_prefix(prefix, str(i)), result=result)
        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for i, op in enumerate(self.op_list):
            op.load_state_dict(state_dict, prefix=_concat_prefix(prefix, str(i)), _internal=True)

        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")
