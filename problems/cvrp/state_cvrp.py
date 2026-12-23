from typing import NamedTuple

import torch


class StateCVRP(NamedTuple):
    """CVRP的状态类"""

    VEHICLE_CAPACITY = 1.0  # 归一化后的车辆最大容量

    coords: torch.Tensor  # 仓库(0号)与客户(1~N号)合并后的坐标
    demand: torch.Tensor  # 仓库(恒为0)与客户合并后的归一化需求
    prev_a: torch.Tensor  # 当前所在节点索引
    used_capacity: torch.Tensor  # 当前车辆已使用的容量
    visited: torch.Tensor  # 当前车辆已访问的节点
    lengths: torch.Tensor  # 行驶总距离
    cur_coord: torch.Tensor  # 当前车辆所在坐标
    i: int  # 当前解码步数

    @staticmethod
    def initialize(input: dict[str, torch.Tensor]) -> "StateCVRP":
        """根据输入字典 {'depot', 'loc', 'demand'} 初始化 CVRP 状态。"""

        depot = input["depot"]
        loc = input["loc"]
        demand = input["demand"]

        batch_size, n_loc, _ = loc.size()
        device = loc.device
        coords = torch.cat([depot.unsqueeze(1), loc], dim=1)  # (B, N+1, 2)
        depot_demand = torch.zeros(batch_size, 1, dtype=demand.dtype, device=device)  # (B, 1)
        demand_with_depot = torch.cat([depot_demand, demand], dim=1)  # (B, N+1)

        return StateCVRP(
            coords=coords,
            demand=demand_with_depot,
            prev_a=torch.zeros(batch_size, 1, dtype=torch.long, device=device),
            used_capacity=torch.zeros(batch_size, 1, dtype=demand.dtype, device=device),
            visited=torch.zeros(batch_size, 1, n_loc + 1, dtype=torch.bool, device=device),
            lengths=torch.zeros(batch_size, 1, dtype=loc.dtype, device=device),
            cur_coord=depot.unsqueeze(1),
            i=0,
        )

    def update(self, selected: torch.Tensor) -> "StateCVRP":
        """选择节点之后更新状态"""
        prev_a = selected.unsqueeze(1)  # (B, 1)
        batch_idx = torch.arange(self.coords.size(0), device=self.coords.device).unsqueeze(
            1
        )  # (B, 1)
        cur_coord = self.coords[batch_idx, prev_a]  # (B, 1, 2)
        lengths = self.lengths + (cur_coord - self.cur_coord).norm(p=2, dim=-1)  # (B, 1)
        selected_demand = self.demand[batch_idx, prev_a]  # (B, 1)
        used_capacity = torch.where(
            prev_a == 0, torch.zeros_like(self.used_capacity), self.used_capacity + selected_demand
        )
        visited = self.visited.scatter(-1, prev_a.unsqueeze(-1), True)  # (B, 1, N+1)
        return self._replace(
            prev_a=prev_a,
            used_capacity=used_capacity,
            visited=visited,
            lengths=lengths,
            cur_coord=cur_coord,
            i=self.i + 1,
        )

    def all_finished(self) -> bool:
        """检查是否已完成访问"""
        return bool(self.visited[:, :, 1:].all().item())

    def get_current_node(self) -> torch.Tensor:
        """获取当前车辆所在节点索引"""
        return self.prev_a

    def get_remaining_capacity(self) -> torch.Tensor:
        """获取当前车辆剩余容量"""
        return self.VEHICLE_CAPACITY - self.used_capacity

    def get_mask(self) -> torch.Tensor:
        """获取当前车辆可访问节点的掩码"""
        visited_loc = self.visited[:, :, 1:]  # (B, 1, N)
        exceeds_cap = (self.demand[:, 1:].unsqueeze(1) + self.used_capacity.unsqueeze(-1)) > (
            self.VEHICLE_CAPACITY + 1e-5
        )  # (B, N, 1)
        mask_loc = visited_loc | exceeds_cap  # (B, 1, N)
        mask_depot = (self.prev_a == 0) & (~visited_loc.all(dim=-1))
        return torch.cat([mask_depot.unsqueeze(-1), mask_loc], dim=-1)  # (B, 1, N+1)

    def get_final_cost(self) -> torch.Tensor:
        """获取最终总行驶距离"""
        assert self.all_finished(), "所有节点尚未访问完毕，无法计算最终总行驶距离"
        depot_coord = self.coords[:, 0:1, :]  # (B, 1, 2)
        return self.lengths + (depot_coord - self.cur_coord).norm(p=2, dim=-1)  # (B, 1)
