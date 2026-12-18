import torch
from torch.utils.data import Dataset
from .state_tsp import StateTSP


class TSP:
    """二维欧氏旅行商问题TSP定义。"""

    NAME = "tsp"

    @staticmethod
    def get_costs(dataset: torch.Tensor, pi: torch.Tensor) -> tuple[torch.Tensor, None]:
        expected = torch.arange(pi.size(1), device=pi.device).unsqueeze(0).expand_as(pi)
        assert (
            expected == pi.sort(dim=1).values
        ).all(), "无效路径：必须恰好包含 0 到 N-1 每个城市一次"
        d = dataset.gather(1, pi.unsqueeze(-1).expand_as(dataset))  # (B, N, 2)
        cost = (d[:, 1:] - d[:, :-1]).norm(p=2, dim=2).sum(dim=1) + (
            d[:, 0] - d[:, -1]
        ).norm(p=2, dim=-1)
        return cost, None

    @staticmethod
    def make_dataset(*args, **kwargs) -> "TSPDataset":
        return TSPDataset(*args, **kwargs)

    @staticmethod
    def make_state(*args, **kwargs) -> StateTSP:
        return StateTSP.initialize(*args, **kwargs)


class TSPDataset(Dataset):
    """TSP 数据集类，用于生成随机城市坐标。"""

    def __init__(self, size: int = 20, num_samples: int = 10000) -> None:
        super().__init__()
        self.data = torch.rand(
            num_samples, size, 2
        )  # 随机生成城市坐标,形状为 (num_samples, size, 2)
        self.size = len(self.data)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]
