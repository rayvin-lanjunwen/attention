"""CVRP 自回归解码状态机定义。"""

from typing import NamedTuple

import torch


class StateCVRP(NamedTuple):
    """有容量约束车辆路径问题（CVRP）自回归解码过程中的不可变状态。

    节点索引约定：0 号为仓库（depot），1~N 号为客户节点；车辆最大容量与客户需求均已归一化至 [0, 1]。
    """

    VEHICLE_CAPACITY = 1.0  # 归一化后的车辆最大容量

    coords: torch.Tensor  # (B, N+1, 2) 仓库 (0 号) 与客户 (1~N 号) 合并后的坐标
    demand: torch.Tensor  # (B, N+1) 仓库 (恒为 0) 与客户合并后的归一化需求
    prev_a: torch.Tensor  # (B, 1) 当前所在节点索引（0 表示仓库，1~N 表示客户）
    used_capacity: torch.Tensor  # (B, 1) 当前趟次车辆已使用的容量（返回仓库时清零）
    visited: torch.Tensor  # (B, 1, N+1) 节点访问记录（True 表示已访问；1~N 位约束客户不重复服务）
    lengths: torch.Tensor  # (B, 1) 当前已累计的行驶总距离
    cur_coord: torch.Tensor  # (B, 1, 2) 当前车辆所在坐标（初始位于仓库）
    i: int  # 已执行的解码步数（从 0 开始）

    @staticmethod
    def initialize(input: dict[str, torch.Tensor]) -> "StateCVRP":
        """根据输入字典初始化 CVRP 解码状态，车辆初始停放在 0 号仓库。

        Args:
            input: 包含以下键的字典：
                - "depot": 仓库二维坐标，形状为 (B, 2)。
                - "loc": 客户二维坐标，形状为 (B, N, 2)。
                - "demand": 归一化后的客户需求，形状为 (B, N)。
        """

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
        """根据当前步所选节点索引 selected (B,) 返回更新后的新状态。"""
        prev_a = selected.unsqueeze(1)  # (B, 1)
        batch_idx = torch.arange(self.coords.size(0), device=self.coords.device).unsqueeze(
            1
        )  # (B, 1)
        cur_coord = self.coords[batch_idx, prev_a]  # (B, 1, 2)
        lengths = self.lengths + (cur_coord - self.cur_coord).norm(p=2, dim=-1)  # (B, 1)
        selected_demand = self.demand[batch_idx, prev_a]  # (B, 1)
        # 返回仓库 (prev_a == 0) 时清空当前载重，否则累加所服务客户的需求
        used_capacity = torch.where(
            prev_a == 0, torch.zeros_like(self.used_capacity), self.used_capacity + selected_demand
        )
        visited = self.visited.scatter(-1, prev_a.unsqueeze(-1), True)  # (B, 1, N+1) 非原地更新
        return self._replace(
            prev_a=prev_a,
            used_capacity=used_capacity,
            visited=visited,
            lengths=lengths,
            cur_coord=cur_coord,
            i=self.i + 1,
        )

    def all_finished(self) -> bool:
        """检查批次内所有实例的全部客户节点（1~N 号）是否均已访问完毕。"""
        return bool(self.visited[:, :, 1:].all().item())

    def get_current_node(self) -> torch.Tensor:
        """获取当前车辆所在节点索引，形状为 (B, 1)。"""
        return self.prev_a

    def get_remaining_capacity(self) -> torch.Tensor:
        """获取当前车辆剩余载重容量，形状为 (B, 1)。"""
        return self.VEHICLE_CAPACITY - self.used_capacity

    def get_mask(self) -> torch.Tensor:
        """获取当前步不可访问节点的布尔掩码，形状为 (B, 1, N+1)，True 表示被屏蔽、不可选择。"""
        visited_loc = self.visited[:, :, 1:]  # (B, 1, N)
        # 加 1e-5 容差，避免浮点累加误差误屏蔽恰好满载（used + demand == 1.0）的合法客户
        exceeds_cap = (self.demand[:, 1:].unsqueeze(1) + self.used_capacity.unsqueeze(-1)) > (
            self.VEHICLE_CAPACITY + 1e-5
        )  # (B, 1, N)
        mask_loc = visited_loc | exceeds_cap  # (B, 1, N) 客户不可选条件：已访问或超载
        # 若当前已在仓库且仍有未访问客户，则屏蔽仓库以防原地死循环；
        # 若该样本客户已全部服务完，则允许停留在仓库等待同批次其余样本完成解码
        mask_depot = (self.prev_a == 0) & (~visited_loc.all(dim=-1))  # (B, 1)
        return torch.cat([mask_depot.unsqueeze(-1), mask_loc], dim=-1)  # (B, 1, N+1)

    def get_final_cost(self) -> torch.Tensor:
        """计算所有路径最终返回仓库后的总行驶距离，形状为 (B, 1)。"""
        assert self.all_finished(), "所有节点尚未访问完毕，无法计算最终总行驶距离"
        depot_coord = self.coords[:, 0:1, :]  # (B, 1, 2)
        # 补上末节点返回仓库的欧氏距离（已在仓库的样本增量为 0）
        return self.lengths + (depot_coord - self.cur_coord).norm(p=2, dim=-1)  # (B, 1)
