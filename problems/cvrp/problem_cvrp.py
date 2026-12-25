"""二维欧氏带容量约束车辆路径问题（CVRP）定义与随机数据集实现。"""

from typing import Optional

import torch
from torch.utils.data import Dataset

from .state_cvrp import StateCVRP


class CVRPDataset(Dataset):
    """CVRP 随机数据集：每个样本包含仓库坐标、客户坐标与归一化需求。"""

    CAPACITIES: dict[int, float] = {
        10: 20.0,
        20: 30.0,
        50: 40.0,
        100: 50.0,
    }

    def __init__(
        self,
        size: int = 20,
        num_samples: int = 10000,
        capacity: Optional[float] = None,
    ) -> None:
        super().__init__()
        if capacity is None:
            if size not in self.CAPACITIES:
                raise ValueError(
                    f"规模 {size} 不在默认容量表 {list(self.CAPACITIES)} 中，请手动指定capacity"
                )
            capacity = self.CAPACITIES[size]
        self.depot = torch.rand(num_samples, 2)  # (num_samples, 2)
        self.loc = torch.rand(num_samples, size, 2)  # (num_samples, size, 2)
        self.demand = torch.randint(1, 10, (num_samples, size)).float() / capacity
        self.size = num_samples

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "depot": self.depot[idx],
            "loc": self.loc[idx],
            "demand": self.demand[idx],
        }


class CVRP:
    """二维欧氏带容量约束的车辆路径问题（CVRP）定义。"""

    NAME = "cvrp"
    VEHICLE_CAPACITY = 1.0

    @staticmethod
    def get_costs(dataset: dict[str, torch.Tensor], pi: torch.Tensor) -> tuple[torch.Tensor, None]:
        """校验路径合法性（客户恰好访问一次且不超载）并计算多子回路总长度 (B,)。"""
        n_loc = dataset["loc"].size(1)

        # 1. 校验每个客户 1~N 恰好访问一次，其余步数只能是回仓库 0
        assert pi.size(1) >= n_loc, "无效路径：路径步数必须不少于客户数量"
        sorted_pi = pi.sort(dim=1).values  # (B, L)
        expected = torch.arange(1, n_loc + 1, device=pi.device).unsqueeze(0)  # (1, N)
        assert (sorted_pi[:, -n_loc:] == expected).all(), "无效路径：每个客户 1~N 必须恰好访问一次"
        assert (sorted_pi[:, :-n_loc] == 0).all(), "无效路径：存在重复访问的客户或非法节点编号"

        # 2. 逐时间步模拟车厢载重，校验每条子回路均不超载
        demand_with_depot = torch.cat(
            [torch.zeros_like(dataset["demand"][:, :1]), dataset["demand"]], dim=1
        )  # (B, N + 1)
        d = demand_with_depot.gather(1, pi)  # (B, L)
        used_cap = torch.zeros_like(d[:, 0])  # (B,)
        for t in range(d.size(1)):
            used_cap = torch.where(pi[:, t] == 0, torch.zeros_like(used_cap), used_cap + d[:, t])
            assert (used_cap <= CVRP.VEHICLE_CAPACITY + 1e-5).all(), "无效路径：存在超载的子回路"

        # 3. 合并仓库与客户坐标，计算三段总距离：仓库->首点 + 路径内部 + 末点->仓库
        loc_with_depot = torch.cat(
            [dataset["depot"].unsqueeze(1), dataset["loc"]], dim=1
        )  # (B, N + 1, 2)
        coords = loc_with_depot.gather(1, pi.unsqueeze(-1).expand(-1, -1, 2))  # (B, L, 2)
        cost = (
            (coords[:, 1:] - coords[:, :-1]).norm(p=2, dim=2).sum(dim=1)
            + (coords[:, 0] - dataset["depot"]).norm(p=2, dim=1)
            + (coords[:, -1] - dataset["depot"]).norm(p=2, dim=1)
        )  # (B,)
        return cost, None

    @staticmethod
    def make_dataset(*args, **kwargs) -> "CVRPDataset":
        """构造 CVRP 随机实例数据集。"""
        return CVRPDataset(*args, **kwargs)

    @staticmethod
    def make_state(*args, **kwargs) -> StateCVRP:
        """初始化 CVRP 自回归解码状态。"""
        return StateCVRP.initialize(*args, **kwargs)
