"""
PyramidKV: 层级自适应 KV Cache 分配，采用金字塔结构。
直接基于 EleutherAI/pythia-70m 实现。

论文：PyramidKV (https://arxiv.org/abs/2406.02069)
"""

import logging
from dataclasses import dataclass

import torch
from torch import nn

from presses.snapkv_press import SnapKVPress

logger = logging.getLogger(__name__)


@dataclass
class PyramidKVPress(SnapKVPress):
    """
    PyramidKV: 金字塔结构的层级自适应 KV Cache 分配。
    低层保留更多 token，高层保留更少。

    参数
    ----------
    compression_ratio : float
        要移除的 KV 对比例。
    window_size : int
        基础窗口大小。
    kernel_size : int
        池化核大小。
    beta : int
        控制金字塔陡峭程度。值越大，层间差异越大。
    """

    compression_ratio: float = 0.0
    window_size: int = 64
    kernel_size: int = 5
    beta: int = 20

    def get_layer_budget(self, module: nn.Module, q_len: int) -> int:
        """根据金字塔形状计算当前层的 KV Cache 预算"""
        assert self.beta >= 1, "Beta 必须 >= 1"

        max_capacity_prompt = self.window_size + q_len * (1 - self.compression_ratio)
        min_num = (max_capacity_prompt - self.window_size) / self.beta
        max_num = (max_capacity_prompt - self.window_size) * 2 - min_num

        if max_num >= q_len - self.window_size:
            max_num = q_len - self.window_size
            min_num = (max_capacity_prompt - self.window_size) * 2 - max_num

        if not (q_len >= max_num >= min_num >= self.window_size):
            n_kept = round(q_len * (1 - self.compression_ratio))
        else:
            steps = (max_num - min_num) / (module.config.num_hidden_layers - 1)
            n_kept = round(max_num - module.layer_idx * steps)

        return max(1, min(n_kept, q_len))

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
        n_kept = self.get_layer_budget(module, k_len)
        indices = scores.topk(n_kept, dim=-1).indices
        head_dim = module.head_dim if hasattr(module, "head_dim") else module.head_size
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

        keys = keys.gather(2, indices).contiguous()
        values = values.gather(2, indices).contiguous()

        return keys, values
