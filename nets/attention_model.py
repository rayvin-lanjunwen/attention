import math
from typing import NamedTuple, Optional

import torch
import torch.nn as nn

from problems import TSP, StateTSP
from .graph_encoder import GraphAttentionEncoder


class AttentionModelFixed(NamedTuple):
    """缓存容器"""

    node_embeddings: torch.Tensor  # (B, N, D) 编码器输出的节点嵌入
    context_node_projected: torch.Tensor  # (B, 1, D) 投影后的整图平均嵌入
    glimpse_key: torch.Tensor
    glimpse_val: torch.Tensor
    logit_key: torch.Tensor


class AttentionModel(nn.Module):
    """TSP问题的注意力模型"""

    def __init__(
        self,
        embedding_dim: int = 128,
        n_encode_layers: int = 3,
        tanh_clipping: float = 10.0,
        normalization: str = "batch",
        n_heads: int = 8,
        problem: type = TSP,
    ) -> None:
        super().__init__()
        assert embedding_dim % n_heads == 0, "embedding_dim 必须能被 n_heads 整除"
        self.embedding_dim = embedding_dim
        self.n_encode_layers = n_encode_layers
        self.decode_type: Optional[str] = None
        self.tanh_clipping = tanh_clipping
        self.n_heads = n_heads
        self.head_dim = embedding_dim // n_heads
        self.problem = problem
        self.init_embed = nn.Linear(2, embedding_dim)  # 输入坐标到嵌入空间的线性映射
        self.embedder = GraphAttentionEncoder(
            n_heads=n_heads,
            embed_dim=embedding_dim,
            n_layers=n_encode_layers,
            node_dim=None,
            normalization=normalization,
        )
        self.W_placeholder = nn.Parameter(
            torch.empty(2 * embedding_dim).uniform_(-1, 1)
        )  # 占位符参数，用于初始化
        self.project_node_embeddings = nn.Linear(
            embedding_dim, 3 * embedding_dim, bias=False
        )  # 将节点嵌入投影到查询、键、值空间
        self.project_fixed_context = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )  # 投影整图平均嵌入
        self.project_step_context = nn.Linear(
            2 * embedding_dim, embedding_dim, bias=False
        )  # 投影步骤上下文
        self.project_out = nn.Linear(embedding_dim, embedding_dim, bias=False)  # 输出投影

    def set_decode_type(self, decode_type: str) -> None:
        """设置解码类型"""
        assert decode_type in ["greedy", "sampling"], "解码类型必须是 'greedy' 或 'sampling'"
        self.decode_type = decode_type

    def _precompute(self, embeddings: torch.Tensor) -> AttentionModelFixed:
        """预计算固定的注意力机制参数"""
        batch_size, graph_size, _ = embeddings.size()
        graph_embed = embeddings.mean(dim=1)  # (B, D)
        fixed_context = self.project_fixed_context(
            graph_embed.unsqueeze(1)
        )  # (B, 1, D) 投影后的整图平均嵌入
        glimpse_key_fixed, glimpse_val_fixed, logit_key_fixed = self.project_node_embeddings(
            embeddings
        ).chunk(
            3, dim=-1
        )  # 将节点嵌入投影到查询、键、值空间
        glimpse_key = glimpse_key_fixed.view(
            batch_size, graph_size, self.n_heads, self.head_dim
        ).transpose(
            1, 2
        )  # (B, H, N, D/H) 转换为多头格式
        glimpse_val = glimpse_val_fixed.view(
            batch_size, graph_size, self.n_heads, self.head_dim
        ).transpose(
            1, 2
        )  # (B, H, N, D/H) 转换为多头格式
        return AttentionModelFixed(
            node_embeddings=embeddings,
            context_node_projected=fixed_context,
            glimpse_key=glimpse_key,
            glimpse_val=glimpse_val,
            logit_key=logit_key_fixed,
        )

    def _get_parallel_step_context(self, embeddings: torch.Tensor, state: StateTSP) -> torch.Tensor:
        """动态上下文"""
        batch_size = embeddings.size(0)
        if state.i == 0:
            return self.W_placeholder.view(1, 1, -1).expand(batch_size, 1, -1)  # (B, 1, 2D) 占位符,
        batch_idx = torch.arange(batch_size, device=embeddings.device).unsqueeze(1)
        first_embed = embeddings[batch_idx, state.first_a]
        prev_embed = embeddings[batch_idx, state.prev_a]
        return torch.cat((first_embed, prev_embed), dim=-1)  # (B, 1, 2D)

    def _one_to_many_logits(
        self,
        query: torch.Tensor,
        glimpse_K: torch.Tensor,
        glimpse_V: torch.Tensor,
        logit_K: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算从一个查询到多个键的logits"""
        batch_size = query.size(0)
        glimpse_Q = query.view(batch_size, 1, self.n_heads, self.head_dim).transpose(1, 2)
        compatibility = torch.matmul(glimpse_Q, glimpse_K.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )
        compatibility = compatibility.masked_fill(mask.unsqueeze(1), float("-inf"))
        attn = torch.softmax(compatibility, dim=-1)
        heads = torch.matmul(attn, glimpse_V)
        glimpse = self.project_out(
            heads.transpose(1, 2).contiguous().view(batch_size, 1, self.embedding_dim)
        )
        logits = torch.matmul(glimpse, logit_K.transpose(-2, -1)).squeeze(1) / math.sqrt(
            self.embedding_dim
        )
        if self.tanh_clipping > 0:
            logits = self.tanh_clipping * torch.tanh(logits)
        logits = logits.masked_fill(mask.squeeze(1), float("-inf"))
        return logits

    def _select_node(self, probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        assert self.decode_type is not None, "请先设置解码类型"
        if self.decode_type == "greedy":
            selected = probs.argmax(dim=-1)
            assert not mask.gather(1, selected.unsqueeze(1)).any(), "选择了已经访问的节点"
        elif self.decode_type == "sampling":
            selected = torch.multinomial(probs, num_samples=1).squeeze(1)
            while mask.gather(1, selected.unsqueeze(1)).any():
                selected = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            raise ValueError(f"不支持的解码类型: {self.decode_type}")
        return selected

    def _calc_log_likelihood(self, _log_p: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        log_p = _log_p.gather(2, a.unsqueeze(-1)).squeeze(-1)
        assert (log_p > -1000).all(), "log_p 中存在极小值,可能选到了已经访问了的城市"
        return log_p.sum(dim=1)

    def _inner(
        self, input: torch.Tensor, embeddings: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """核心解码循环"""
        outputs: list[torch.Tensor] = []
        sequences: list[torch.Tensor] = []
        state = self.problem.make_state(input)
        fixed = self._precompute(embeddings)
        while not state.all_finished():
            step_context = self._get_parallel_step_context(fixed.node_embeddings, state)
            query = fixed.context_node_projected + self.project_step_context(step_context)
            mask = state.get_mask()
            logits = self._one_to_many_logits(
                query, fixed.glimpse_key, fixed.glimpse_val, fixed.logit_key, mask
            )
            log_p = torch.log_softmax(logits, dim=-1)
            selected = self._select_node(log_p.exp(), mask.squeeze(1))
            state = state.update(selected)
            outputs.append(log_p)
            sequences.append(selected)
        return torch.stack(outputs, dim=1), torch.stack(sequences, dim=1)

    def forward(self, input: torch.Tensor, return_pi: bool = False) -> tuple[torch.Tensor, ...]:
        embeddings, _ = self.embedder(self.init_embed(input))
        _log_p, pi = self._inner(input, embeddings)
        cost, _ = self.problem.get_costs(input, pi)
        ll = self._calc_log_likelihood(_log_p, pi)
        if return_pi:
            return cost, ll, pi
        else:
            return cost, ll
