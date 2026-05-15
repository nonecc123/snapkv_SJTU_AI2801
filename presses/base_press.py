"""
KV Cache 压缩基类，基于 EleutherAI/pythia-70m 实现。
"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Generator

import torch
from torch import nn
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


@dataclass
class BasePress:

    def post_init_from_model(self, model: PreTrainedModel):
        pass

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("子类必须实现 compress 方法")

    def forward_hook(self, module: nn.Module, input: tuple, kwargs: dict, output: tuple):
        """
        forward hook，在 prefill 阶段压缩 KV Cache。
        hook 接收: input=(hidden_states,), kwargs 包含 layer_past/position_embeddings 等。
        """
        hidden_states = input[0]
        cache = kwargs["layer_past"]

        if cache is None:
            return output

        cache_position = kwargs.get("cache_position", None)
        if cache_position is not None:
            q_len = hidden_states.shape[1]
            if cache_position[-1] > q_len:
                return output

        cache_layer = cache.layers[module.layer_idx]
        keys = cache_layer.keys
        values = cache_layer.values

        keys, values = self.compress(module, hidden_states, keys, values, output[1], kwargs)

        cache_layer.keys = keys
        cache_layer.values = values

        return output

    @contextmanager
    def __call__(self, model: PreTrainedModel) -> Generator:
        """
        上下文管理器：将压缩方法注册到模型的所有注意力层。
        通过 model.base_model 访问骨干网络，遍历其 layers 中的 attention 模块。
        """
        self.post_init_from_model(model)
        backbone = model.base_model
        hooks = []
        try:
            for layer in backbone.layers:
                attn = layer.attention
                if not hasattr(attn, "rotary_emb") and hasattr(backbone, "rotary_emb"):
                    attn.rotary_emb = backbone.rotary_emb
                hooks.append(
                    attn.register_forward_hook(self.forward_hook, with_kwargs=True)
                )
            yield
        finally:
            for hook in hooks:
                hook.remove()
