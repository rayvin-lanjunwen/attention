"""TSP 自回归解码状态机定义。"""

from typing import NamedTuple, Optional
import torch


class StateTSP(NamedTuple):
    """TSP 自回归解码过程中的不可变状态。"""

    loc: torch.Tensor  # (B, N, 2) 城市坐标
    first_a: torch.Tensor  # (B, 1) 起点城市索引（i=0 时为占位值 0，首步更新后固定）
    prev_a: torch.Tensor  # (B, 1) 上一步选择的城市索引（i=0 时为占位值 0）
    visited: torch.Tensor  # (B, 1, N) 已访问城市的布尔掩码（True 表示已访问）
    lengths: torch.Tensor  # (B, 1) 当前已累计的开路径长度（不含末步回起点的闭合边）
    cur_coord: Optional[torch.Tensor]  # (B, 1, 2) 当前所在城市坐标（第 0 步前为 None）
    i: int  # 已执行的解码步数（从 0 开始）

    @staticmethod
    def initialize(loc: torch.Tensor) -> "StateTSP":
        """根据批量城市坐标 loc (B, N, 2) 初始化 TSP 解码状态。"""
        batch_size, n_loc, _ = loc.size()

        prev_a = torch.zeros(batch_size, 1, dtype=torch.long, device=loc.device)
        return StateTSP(
            loc=loc,
            first_a=prev_a,
            prev_a=prev_a,
            visited=torch.zeros(
                batch_size, 1, n_loc, dtype=torch.bool, device=loc.device
            ),
            lengths=torch.zeros(batch_size, 1, dtype=loc.dtype, device=loc.device),
            cur_coord=None,
            i=0,
        )

    def update(self, selected: torch.Tensor) -> "StateTSP":
        """根据当前步所选城市索引 selected (B,) 返回更新后的新状态。"""
        prev_a = selected.unsqueeze(1)  # (B, 1) 选择的城市索引
        batch_idx = torch.arange(self.loc.size(0), device=self.loc.device).unsqueeze(1)
        cur_coord = self.loc[batch_idx, prev_a]  # (B, 1, 2) 当前选择的城市坐标
        lengths = self.lengths
        if self.cur_coord is not None:  # 第 0 步仅落脚到起点，不累加路程
            lengths = self.lengths + (cur_coord - self.cur_coord).norm(p=2, dim=-1)
        first_a = prev_a if self.i == 0 else self.first_a  # 仅第 0 步记录起点编号
        visited = self.visited.scatter(
            -1, prev_a.unsqueeze(-1), True
        )  # 非原地更新掩码，避免修改旧状态
        return self._replace(
            first_a=first_a,
            prev_a=prev_a,
            visited=visited,
            lengths=lengths,
            cur_coord=cur_coord,
            i=self.i + 1,
        )

    def all_finished(self) -> bool:
        """检查是否已访问全部 N 个城市。"""
        return self.i >= self.loc.size(1)

    def get_current_node(self) -> torch.Tensor:
        """获取当前所在城市索引，形状为 (B, 1)。"""
        return self.prev_a

    def get_mask(self) -> torch.Tensor:
        """获取当前步不可访问节点的布尔掩码，形状为 (B, 1, N)，True 表示已访问、不可再选择。"""
        return self.visited

    def get_final_cost(self) -> torch.Tensor:
        """计算闭合路径的欧氏总代价，形状为 (B, 1)。"""
        assert self.all_finished(), "路径尚未走完，无法计算闭合总代价"
        assert self.cur_coord is not None, "当前坐标为空，无法计算闭合总代价"
        batch_idx = torch.arange(self.loc.size(0), device=self.loc.device).unsqueeze(1)
        first_coord = self.loc[batch_idx, self.first_a]
        return self.lengths + (first_coord - self.cur_coord).norm(
            p=2, dim=-1
        )  # (B, 1) 补上终点回到起点的闭合边长度
