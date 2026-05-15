"""Knorm KV Cache 压缩。"""

from dataclasses import dataclass

import torch
from torch import nn

from presses.base_press import BasePress


@dataclass
class KnormPress(BasePress):
    """
    按参考实现使用 score = -||K||_2，因此保留较小范数的 key。
    """

    compression_ratio: float = 0.0

    def __post_init__(self):
        assert 0 <= self.compression_ratio < 1, "compression_ratio 必须在 0 到 1 之间"

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> torch.Tensor:
        """返回每个 key 的负 L2 范数。"""
        return -keys.norm(dim=-1)

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.compression_ratio == 0:
            return keys, values

        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)

        k_len = keys.shape[2]
        n_kept = int(k_len * (1 - self.compression_ratio))
        indices = scores.topk(n_kept, dim=-1).indices
        head_dim = module.head_dim if hasattr(module, "head_dim") else module.head_size
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

        keys = keys.gather(2, indices).contiguous()
        values = values.gather(2, indices).contiguous()

        return keys, values
