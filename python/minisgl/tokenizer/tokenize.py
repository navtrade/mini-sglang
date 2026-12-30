from __future__ import annotations

from typing import List

import torch
from minisgl.message import TokenizeMsg
from transformers import PreTrainedTokenizerBase


class TokenizeManager:
    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[torch.Tensor]:
        """
        apply_chat_template 会根据模型 tokenizer 中保存的 chat_template 
        把消息列表转换成模型需要的完整文本。

        例如模型可能需要如下，具体格式由模型的 chat template 决定
            <|system|>
            You are helpful.
            <|user|>
            Hello
            <|assistant|>
        """

        results: List[torch.Tensor] = []
        # TODO: batch tokenization
        for msg in msgs:
            if isinstance(msg.text, list):
                prompt = self.tokenizer.apply_chat_template(
                    msg.text,
                    tokenize=False,
                    # 表示在结尾添加 assistant 的生成起始提示，
                    # 使模型知道现在应该开始生成 assistant 回复。
                    add_generation_prompt=True,
                )
                assert isinstance(prompt, str)
            else:
                prompt = msg.text
            input_ids: torch.Tensor = (  # type: ignore
                self.tokenizer.encode(prompt, return_tensors="pt")
            )
            results.append(input_ids.view(-1).to(torch.int32))
        return results
