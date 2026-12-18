import math
from typing import Optional

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""

    def __init__(self, n_heads: int, embed_dim: int) -> None:
        super().__init__()
        assert embed_dim % n_heads == 0, "embed_dim 必须能被 n_heads 整除"
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // n_heads
        self.norm_factor = 1.0 / math.sqrt(self.head_dim)
        self.W_query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_val = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_out = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, q: torch.Tensor, h: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算多头注意力输出。若 h 为 None，则执行自注意力。"""
        if h is None:
            h = q
        batch_size, n_query, _ = q.size()
        graph_size = h.size(1)
        Q = self.W_query(q)
        K = self.W_key(h)
        V = self.W_val(h)
        Q = Q.view(batch_size, n_query, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)
        compatibility = self.norm_factor * torch.matmul(Q, K.transpose(-2, -1))
        attn = torch.softmax(compatibility, dim=-1)
        heads = torch.matmul(attn, V)
        out = heads.transpose(1, 2).contiguous().view(batch_size, n_query, self.embed_dim)
        return self.W_out(out)


class Normalization(nn.Module):
    """归一化层"""

    def __init__(self, embed_dim: int, normalization: str = "batch") -> None:
        super().__init__()
        if normalization == "batch":
            self.normalizer = nn.BatchNorm1d(embed_dim, affine=True)
        elif normalization == "instance":
            self.normalizer = nn.InstanceNorm1d(embed_dim, affine=True, track_running_stats=False)
        else:
            raise ValueError(f"不支持的归一化类型: {normalization}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.normalizer, nn.BatchNorm1d):
            return self.normalizer(x.view(-1, x.size(-1))).view(x.shape)
        elif isinstance(self.normalizer, nn.InstanceNorm1d):
            return self.normalizer(x.transpose(1, 2)).transpose(1, 2)
        else:
            raise ValueError(f"不支持的归一化类型: {type(self.normalizer)}")


class MultiHeadAttentionLayer(nn.Module):
    """多头注意力层，包含残差连接和归一化"""

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        feed_forward_hidden: int = 512,
        normalization: str = "batch",
    ) -> None:
        super().__init__()
        self.mha = MultiHeadAttention(n_heads=n_heads, embed_dim=embed_dim)
        self.norm1 = Normalization(embed_dim=embed_dim, normalization=normalization)
        if feed_forward_hidden > 0:
            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, feed_forward_hidden),
                nn.ReLU(),
                nn.Linear(feed_forward_hidden, embed_dim),
            )
        else:
            self.ffn = nn.Linear(embed_dim, embed_dim)
        self.norm2 = Normalization(embed_dim=embed_dim, normalization=normalization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x + self.mha(x))
        out = self.norm2(h + self.ffn(h))
        return out


class GraphAttentionEncoder(nn.Module):
    """图注意力编码器"""

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        n_layers: int,
        node_dim: Optional[int] = None,
        normalization: str = "batch",
        feed_forward_hidden: int = 512,
    ) -> None:
        super().__init__()
        if node_dim is not None:
            self.init_embed = nn.Linear(node_dim, embed_dim)
        else:
            self.init_embed = None
        self.layers = nn.ModuleList(
            [
                MultiHeadAttentionLayer(
                    n_heads=n_heads,
                    embed_dim=embed_dim,
                    feed_forward_hidden=feed_forward_hidden,
                    normalization=normalization,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.init_embed is not None:
            h = self.init_embed(x)
        else:
            h = x
        for layer in self.layers:
            h = layer(h)
        graph_embed = h.mean(dim=1)
        return h, graph_embed
