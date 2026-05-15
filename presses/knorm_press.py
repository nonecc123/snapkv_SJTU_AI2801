"""
Knorm: 基于 Key 向量 L2 范数的 KV Cache 压缩算法。
直接基于 EleutherAI/pythia-70m 实现。

论文：https://arxiv.org/pdf/2406.11430
实现：与 NVIDIA kvpress 参考实现保持一致，使用 score = -||K||_2，
     再保留分数最高的 KV 对，因此优先保留范数较小的 key。
"""

from dataclasses import dataclass

import torch
from torch import nn

from presses.base_press import BasePress


@dataclass
class KnormPress(BasePress):
    """
    Knorm: 基于 Key 向量 L2 范数的 KV Cache 压缩。

    与基于注意力的方法（SnapKV、PyramidKV）不同，Knorm 完全不依赖注意力权重，
    而是直接从 key 向量的几何特征（模长）判断重要性。
    本实现按参考代码行为保留较小范数的 key。

    参数
    ----------
    compression_ratio : float
        要移除的 KV 对比例（0 到 1 之间）。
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
        """计算每个 KV 对的重要性分数：key 向量的负 L2 范数。"""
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
