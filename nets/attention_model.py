"""路径规划问题的注意力模型（Attention Model, Kool et al., ICLR 2019）。"""

import math
from typing import NamedTuple, Optional, Union

import torch
import torch.nn as nn

from problems import TSP, StateCVRP, StateTSP
from .graph_encoder import GraphAttentionEncoder


class AttentionModelFixed(NamedTuple):
    """解码前预计算的静态上下文与投影缓存。

    编码器输出的节点嵌入在自回归解码的各个时间步中保持不变，提前完成线性投影可避免
    在解码循环内重复计算 O(N) 次投影矩阵乘法。
    """

    node_embeddings: torch.Tensor  # (B, N, D) 编码器输出的节点嵌入
    context_node_projected: torch.Tensor  # (B, 1, D) 投影后的整图平均嵌入（静态上下文查询项）
    glimpse_key: torch.Tensor  # (B, H, N, D/H) 多头 glimpse 注意力的键 (K)
    glimpse_val: torch.Tensor  # (B, H, N, D/H) 多头 glimpse 注意力的值 (V)
    logit_key: torch.Tensor  # (B, N, D) 最终单头指针打分的键 (K)


class AttentionModel(nn.Module):
    """基于编码器-自回归解码器架构的路由问题注意力模型（支持 TSP 与 CVRP）。

    编码阶段由 GraphAttentionEncoder 提取节点与整图表示；解码阶段每步结合静态图嵌入
    与动态路径上下文，先通过多头 glimpse 注意力细化查询向量，再经单头兼容性打分与
    Tanh 裁剪输出各可行节点的对数概率分布。
    """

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
        self.is_vrp = problem.NAME == "cvrp"

        if self.is_vrp:
            # CVRP：仓库为 2 维坐标，客户为 3 维特征 (x, y, demand)，用独立线性层区分角色
            self.init_embed_depot = nn.Linear(2, embedding_dim)
            self.init_embed = nn.Linear(3, embedding_dim)
            # 动态上下文为 [当前节点嵌入 h_{pi_{t-1}}; 剩余容量 D_t]，维度 D + 1
            step_context_dim = embedding_dim + 1
        elif problem.NAME == "tsp":
            # TSP：原始二维坐标 (B, N, 2) -> (B, N, D)
            self.init_embed = nn.Linear(2, embedding_dim)
            # 解码第 0 步尚无起点/上一节点时，用于替代 [h_{pi_0}; h_{pi_{t-1}}] 的可学习占位向量 [v^f, v^l]
            self.W_placeholder = nn.Parameter(torch.empty(2 * embedding_dim).uniform_(-1, 1))
            step_context_dim = 2 * embedding_dim
        else:
            raise ValueError(f"暂不支持的问题类型: {problem.NAME}")

        self.embedder = GraphAttentionEncoder(
            n_heads=n_heads,
            embed_dim=embedding_dim,
            n_layers=n_encode_layers,
            node_dim=None,
            normalization=normalization,
        )
        # 一次性将节点嵌入投影为 glimpse_K、glimpse_V 与最终指针打分的 logit_K（3 * D）
        self.project_node_embeddings = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
        # 将上下文查询的线性投影拆分为静态项 W_fixed * h_bar 与动态项 W_step * step_context
        self.project_fixed_context = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.project_step_context = nn.Linear(step_context_dim, embedding_dim, bias=False)
        # 多头 glimpse 注意力的输出投影矩阵 W^O
        self.project_out = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def set_decode_type(self, decode_type: str) -> None:
        """设置自回归解码策略：'greedy'（贪心验证/基线）或 'sampling'（策略采样训练）。"""
        assert decode_type in ["greedy", "sampling"], "解码类型必须是 'greedy' 或 'sampling'"
        self.decode_type = decode_type

    def _init_embed(self, input: Union[torch.Tensor, dict[str, torch.Tensor]]) -> torch.Tensor:
        """将原始问题输入映射到初始节点嵌入张量。

        - TSP:  input (B, N, 2) -> (B, N, D)
        - CVRP: input {'depot': (B, 2), 'loc': (B, N, 2), 'demand': (B, N)} -> (B, N + 1, D)，
                其中 0 号位为仓库嵌入，1~N 号位为客户嵌入。
        """
        if self.is_vrp:
            assert isinstance(input, dict), "CVRP 输入必须是包含 depot、loc、demand 的字典"
            depot_embed = self.init_embed_depot(input["depot"]).unsqueeze(1)  # (B, 1, D)
            node_feats = torch.cat(
                (input["loc"], input["demand"].unsqueeze(-1)), dim=-1
            )  # (B, N, 3)
            node_embed = self.init_embed(node_feats)  # (B, N, D)
            return torch.cat((depot_embed, node_embed), dim=1)  # (B, N + 1, D)
        return self.init_embed(input)  # (B, N, D)

    def _precompute(self, embeddings: torch.Tensor) -> AttentionModelFixed:
        """预计算整图静态上下文查询以及解码各步共享的 K/V 投影。"""
        batch_size, graph_size, _ = embeddings.size()
        graph_embed = embeddings.mean(dim=1)  # (B, D) 整图均值嵌入
        fixed_context = self.project_fixed_context(
            graph_embed.unsqueeze(1)
        )  # (B, 1, D) 静态上下文查询项

        # 一次性投影并切分为 glimpse 的 K、V 与最终指针打分的 K，各为 (B, N, D)
        glimpse_key_fixed, glimpse_val_fixed, logit_key_fixed = self.project_node_embeddings(
            embeddings
        ).chunk(3, dim=-1)

        # 将 glimpse 的 K、V 重塑为多头格式: (B, N, D) -> (B, H, N, D/H)
        glimpse_key = glimpse_key_fixed.view(
            batch_size, graph_size, self.n_heads, self.head_dim
        ).transpose(1, 2)
        glimpse_val = glimpse_val_fixed.view(
            batch_size, graph_size, self.n_heads, self.head_dim
        ).transpose(1, 2)

        return AttentionModelFixed(
            node_embeddings=embeddings,
            context_node_projected=fixed_context,
            glimpse_key=glimpse_key,
            glimpse_val=glimpse_val,
            logit_key=logit_key_fixed,
        )

    def _get_parallel_step_context(
        self, embeddings: torch.Tensor, state: Union[StateTSP, StateCVRP]
    ) -> torch.Tensor:
        """构造当前解码步的动态路径上下文特征。

        - CVRP: 拼接当前节点嵌入与剩余容量 [h_{pi_{t-1}}; D_t]，形状为 (B, 1, D + 1)；
                第 0 步车辆停在 0 号仓库且满载，直接取 [h_0; 1.0]，无需占位向量。
        - TSP:  第 0 步广播 W_placeholder，其余步拼接 [h_{pi_0}; h_{pi_{t-1}}]，形状为 (B, 1, 2D)。
        """
        batch_size = embeddings.size(0)
        batch_idx = torch.arange(batch_size, device=embeddings.device).unsqueeze(1)
        if self.is_vrp:
            cur_node = state.get_current_node()  # (B, 1)
            cur_embed = embeddings[batch_idx, cur_node]  # (B, 1, D)
            remaining_cap = state.get_remaining_capacity().unsqueeze(-1)  # (B, 1, 1)
            return torch.cat((cur_embed, remaining_cap), dim=-1)  # (B, 1, D + 1)

        if state.i == 0:
            return self.W_placeholder.view(1, 1, -1).expand(batch_size, 1, -1)  # (B, 1, 2D)
        first_embed = embeddings[batch_idx, state.first_a]  # (B, 1, D)
        prev_embed = embeddings[batch_idx, state.prev_a]  # (B, 1, D)
        return torch.cat((first_embed, prev_embed), dim=-1)  # (B, 1, 2D)

    def _one_to_many_logits(
        self,
        query: torch.Tensor,
        glimpse_K: torch.Tensor,
        glimpse_V: torch.Tensor,
        logit_K: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """执行两阶段解码注意力（多头 Glimpse + 单头 Pointer），输出各节点的未归一化 logits。

        Args:
            query: 当前步上下文查询，形状为 (B, 1, D)。
            glimpse_K: 多头 glimpse 键，形状为 (B, H, N, D/H)。
            glimpse_V: 多头 glimpse 值，形状为 (B, H, N, D/H)。
            logit_K: 单头指针打分键，形状为 (B, N, D)。
            mask: 不可访问节点布尔掩码，形状为 (B, 1, N)，True 表示屏蔽。

        Returns:
            各候选节点的 logits，形状为 (B, N)，被屏蔽位置恒为 -inf。
        """
        batch_size = query.size(0)

        # 1. 第一阶段：多头 Glimpse 注意力，从可行节点聚合上下文得到细化查询 h'_(c)
        glimpse_Q = query.view(batch_size, 1, self.n_heads, self.head_dim).transpose(
            1, 2
        )  # (B, H, 1, D/H)
        compatibility = torch.matmul(glimpse_Q, glimpse_K.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )  # (B, H, 1, N)
        compatibility = compatibility.masked_fill(mask.unsqueeze(1), float("-inf"))
        attn = torch.softmax(compatibility, dim=-1)  # (B, H, 1, N)
        heads = torch.matmul(attn, glimpse_V)  # (B, H, 1, D/H)
        glimpse = self.project_out(
            heads.transpose(1, 2).contiguous().view(batch_size, 1, self.embedding_dim)
        )  # (B, 1, D)

        # 2. 第二阶段：单头指针兼容性打分 + 可选 Tanh 裁剪（控制探索范围并稳定梯度）
        logits = torch.matmul(glimpse, logit_K.transpose(-2, -1)).squeeze(1) / math.sqrt(
            self.embedding_dim
        )  # (B, N)
        if self.tanh_clipping > 0:
            logits = self.tanh_clipping * torch.tanh(logits)
        logits = logits.masked_fill(mask.squeeze(1), float("-inf"))
        return logits

    def _select_node(self, probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """根据当前解码策略从节点概率分布 probs (B, N) 中选出下一步节点索引 (B,)。"""
        assert self.decode_type is not None, "请先设置解码类型"
        if self.decode_type == "greedy":
            selected = probs.argmax(dim=-1)
            assert not mask.gather(1, selected.unsqueeze(1)).any(), "选择了已经访问的节点"
        elif self.decode_type == "sampling":
            selected = torch.multinomial(probs, num_samples=1).squeeze(1)
            # 防御浮点累计和舍入误差导致 multinomial 偶发采中零概率已屏蔽节点
            while mask.gather(1, selected.unsqueeze(1)).any():
                selected = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            raise ValueError(f"不支持的解码类型: {self.decode_type}")
        return selected

    def _calc_log_likelihood(self, _log_p: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """按所选路径 a (B, T) 索引每步对数概率 _log_p (B, T, N) 并求和，得整条轨迹的对数似然 (B,)。"""
        log_p = _log_p.gather(2, a.unsqueeze(-1)).squeeze(-1)  # (B, T)
        assert (log_p > -1000).all(), "log_p 中存在极小值,可能选到了已经访问了的城市"
        return log_p.sum(dim=1)  # (B,)

    def _inner(
        self,
        input: Union[torch.Tensor, dict[str, torch.Tensor]],
        embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """核心自回归解码循环。

        Args:
            input: 原始问题输入（TSP 为 (B, N, 2) 张量，CVRP 为 depot/loc/demand 字典）。
            embeddings: 编码器输出的节点嵌入，TSP 为 (B, N, D)，CVRP 为 (B, N + 1, D)。

        Returns:
            (_log_p, pi):
                - _log_p: 各时间步所有候选节点的对数概率分布，形状为 (B, T, num_nodes)。
                - pi: 自回归构造的完整访问序列，形状为 (B, T)。
        """
        outputs: list[torch.Tensor] = []
        sequences: list[torch.Tensor] = []
        state = self.problem.make_state(input)
        fixed = self._precompute(embeddings)
        while not state.all_finished():
            step_context = self._get_parallel_step_context(fixed.node_embeddings, state)
            # 合并静态整图上下文与动态步上下文得到完整查询向量 (B, 1, D)
            query = fixed.context_node_projected + self.project_step_context(step_context)
            mask = state.get_mask()
            logits = self._one_to_many_logits(
                query, fixed.glimpse_key, fixed.glimpse_val, fixed.logit_key, mask
            )
            log_p = torch.log_softmax(logits, dim=-1)  # (B, N)
            selected = self._select_node(log_p.exp(), mask.squeeze(1))  # (B,)
            state = state.update(selected)
            outputs.append(log_p)
            sequences.append(selected)
        return torch.stack(outputs, dim=1), torch.stack(sequences, dim=1)

    def forward(
        self,
        input: Union[torch.Tensor, dict[str, torch.Tensor]],
        return_pi: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """端到端编码、自回归解码并计算路径代价与策略对数似然。

        Args:
            input: 批量问题输入，TSP 为城市坐标 (B, N, 2)，CVRP 为 {'depot', 'loc', 'demand'} 字典。
            return_pi: 是否额外返回解码得到的节点访问序列 pi。

        Returns:
            默认返回 (cost, ll)，形状均为 (B,)；当 return_pi=True 时返回 (cost, ll, pi)，
            其中 pi 形状为 (B, T)。
        """
        embeddings, _ = self.embedder(self._init_embed(input))
        _log_p, pi = self._inner(input, embeddings)
        cost, _ = self.problem.get_costs(input, pi)
        ll = self._calc_log_likelihood(_log_p, pi)
        if return_pi:
            return cost, ll, pi
        else:
            return cost, ll
