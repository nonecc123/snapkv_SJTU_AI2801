"""SnapKV 压缩实现。"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from presses.base_press import BasePress


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 query 应用部分 RoPE。"""
    rotary_ndims = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_rot = q[..., :rotary_ndims]
    q_pass = q[..., rotary_ndims:]
    q_rot = (q_rot * cos) + (_rotate_half(q_rot) * sin)

    return torch.cat([q_rot, q_pass], dim=-1)


def _get_prerope_query(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """从融合的 QKV 投影中取出 pre-RoPE query。"""
    bsz, q_len, _ = hidden_states.shape
    num_heads = module.config.num_attention_heads
    head_dim = module.head_dim if hasattr(module, "head_dim") else module.head_size

    qkv = module.query_key_value(hidden_states)
    qkv = qkv.view(bsz, q_len, num_heads, 3 * head_dim).transpose(1, 2)
    query_states = qkv[..., :head_dim]

    return query_states


@dataclass
class SnapKVPress(BasePress):
    """
    用最近窗口的注意力模式给历史 token 打分。
    """

    compression_ratio: float = 0.0
    window_size: int = 64
    kernel_size: int = 5

    def __post_init__(self):
        assert 0 <= self.compression_ratio < 1, "compression_ratio 必须在 0 到 1 之间"

    @staticmethod
    def compute_window_attention(module, hidden_states, keys, window_size, position_embeddings):
        """计算窗口 query 对历史 key 的注意力权重。"""
        bsz, _, k_len, head_size = keys.shape

        query_states = _get_prerope_query(module, hidden_states[:, -window_size:])

        cos, sin = position_embeddings
        cos, sin = cos[:, -window_size:], sin[:, -window_size:]
        query_states = _apply_rotary_pos_emb(query_states, cos, sin)

        attn_weights = torch.matmul(query_states, keys.transpose(2, 3)) / math.sqrt(head_size)

        attention_mask = torch.ones_like(attn_weights) * float("-inf")
        attention_mask = torch.triu(attention_mask, diagonal=k_len - window_size + 1)
        attn_weights += attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = attn_weights[..., :-window_size]

        return attn_weights

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> torch.Tensor:
        """计算每个 KV 对的重要性分数。"""
        bsz, _, k_len, _ = keys.shape
        effective_window = min(self.window_size, k_len - 1)
        if effective_window < 1:
            effective_window = 1

        if attentions is not None:
            attn_weights = attentions[..., -effective_window:, :-effective_window]
        else:
            attn_weights = self.compute_window_attention(
                module, hidden_states, keys, effective_window, kwargs["position_embeddings"]
            )

        scores = attn_weights.mean(dim=-2)
        scores = F.avg_pool1d(scores, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)

        # GQA 需要先合并同组 query head。
        num_kv_heads = getattr(module.config, "num_key_value_heads", module.config.num_attention_heads)
        num_key_value_groups = module.config.num_attention_heads // num_kv_heads
        scores = scores.view(bsz, num_kv_heads, num_key_value_groups, k_len - effective_window)
        scores = scores.mean(2)

        scores = F.pad(scores, (0, effective_window), value=scores.max().item() + 1)

        return scores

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
