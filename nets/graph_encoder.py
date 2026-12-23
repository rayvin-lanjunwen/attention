"""基于 Transformer 架构的多头图注意力编码器（Kool et al., ICLR 2019）。"""

import math
from typing import Optional

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """缩放点积多头注意力（Scaled Dot-Product Multi-Head Attention）。

    按 Kool et al. (2019) 实现，Q/K/V/O 线性投影均不带偏置；支持自注意力与交叉注意力。
    """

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
        """计算多头注意力输出。

        Args:
            q: 查询张量，形状为 (B, N_q, D)。
            h: 键值来源张量，形状为 (B, N_k, D)；若为 None 则令 h = q，执行自注意力。

        Returns:
            注意力聚合后的特征张量，形状为 (B, N_q, D)。
        """
        if h is None:
            h = q
        batch_size, n_query, _ = q.size()
        graph_size = h.size(1)

        # 线性投影并拆分为多头: (B, N, D) -> (B, H, N, D/H)
        Q = self.W_query(q)
        K = self.W_key(h)
        V = self.W_val(h)
        Q = Q.view(batch_size, n_query, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)

        # 缩放点积注意力: softmax(Q K^T / sqrt(d_k)) V
        compatibility = self.norm_factor * torch.matmul(Q, K.transpose(-2, -1))  # (B, H, N_q, N_k)
        attn = torch.softmax(compatibility, dim=-1)  # (B, H, N_q, N_k)
        heads = torch.matmul(attn, V)  # (B, H, N_q, D/H)

        # 拼接多头并做输出投影: (B, H, N_q, D/H) -> (B, N_q, D)
        out = heads.transpose(1, 2).contiguous().view(batch_size, n_query, self.embed_dim)
        return self.W_out(out)


class Normalization(nn.Module):
    """面向图节点特征 (B, N, D) 的归一化层，支持 BatchNorm 与 InstanceNorm。"""

    def __init__(self, embed_dim: int, normalization: str = "batch") -> None:
        super().__init__()
        if normalization == "batch":
            self.normalizer = nn.BatchNorm1d(embed_dim, affine=True)
        elif normalization == "instance":
            self.normalizer = nn.InstanceNorm1d(embed_dim, affine=True, track_running_stats=False)
        else:
            raise ValueError(f"不支持的归一化类型: {normalization}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对节点特征张量 (B, N, D) 执行归一化并保持原形状返回。"""
        if isinstance(self.normalizer, nn.BatchNorm1d):
            # 展平为 (B*N, D) 跨批次内所有节点统计特征均值与方差，保持节点排列等变性
            return self.normalizer(x.view(-1, x.size(-1))).view(x.shape)
        elif isinstance(self.normalizer, nn.InstanceNorm1d):
            # 转置为 (B, D, N) 仅在单张图的 N 个节点内部归一化，对跨规模分布偏移更稳健
            return self.normalizer(x.transpose(1, 2)).transpose(1, 2)
        else:
            raise ValueError(f"不支持的归一化类型: {type(self.normalizer)}")


class MultiHeadAttentionLayer(nn.Module):
    """单层图注意力编码块（Post-Norm 结构：MHA + 残差/归一化 + FFN + 残差/归一化）。

    计算公式对应 Kool et al. (2019) Eq. (2)-(3)：
        h_hat = Norm1(x + MHA(x))
        out   = Norm2(h_hat + FFN(h_hat))
    """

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
            # 标准两层逐节点前馈网络（默认隐藏层维度 512）
            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, feed_forward_hidden),
                nn.ReLU(),
                nn.Linear(feed_forward_hidden, embed_dim),
            )
        else:
            self.ffn = nn.Linear(embed_dim, embed_dim)
        self.norm2 = Normalization(embed_dim=embed_dim, normalization=normalization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，输入输出形状均为 (B, N, D)。"""
        h = self.norm1(x + self.mha(x))
        out = self.norm2(h + self.ffn(h))
        return out


class GraphAttentionEncoder(nn.Module):
    """全连接图上的多层多头注意力编码器。

    不使用位置编码，因此输出的节点嵌入满足排列等变性，均值池化得到的整图嵌入满足排列不变性。
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        n_layers: int,
        node_dim: Optional[int] = None,
        normalization: str = "batch",
        feed_forward_hidden: int = 512,
    ) -> None:
        """初始化图注意力编码器。

        Args:
            n_heads: 多头注意力的头数 H。
            embed_dim: 节点嵌入维度 D。
            n_layers: 堆叠的注意力编码层数 L。
            node_dim: 原始节点特征维度；若为 None，则假定输入已由外部模块映射到 D 维。
            normalization: 归一化类型，可选 "batch" 或 "instance"。
            feed_forward_hidden: 前馈网络隐藏层维度（<=0 时退化为单层线性映射）。
        """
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
        """编码输入图并返回节点嵌入与整图嵌入。

        Args:
            x: 节点输入张量，形状为 (B, N, node_dim) 或 (B, N, D)。

        Returns:
            (h, graph_embed):
                - h: 最终节点嵌入，形状为 (B, N, D)。
                - graph_embed: 节点均值池化得到的整图嵌入，形状为 (B, D)。
        """
        if self.init_embed is not None:
            h = self.init_embed(x)  # (B, N, D)
        else:
            h = x
        for layer in self.layers:
            h = layer(h)
        graph_embed = h.mean(dim=1)  # (B, D) 整图均值池化表示
        return h, graph_embed
