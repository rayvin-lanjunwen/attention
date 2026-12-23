"""二维欧氏旅行商问题（TSP）定义与随机数据集实现。"""

import torch
from torch.utils.data import Dataset
from .state_tsp import StateTSP


class TSP:
    """二维欧氏旅行商问题（TSP）定义。"""

    NAME = "tsp"

    @staticmethod
    def get_costs(dataset: torch.Tensor, pi: torch.Tensor) -> tuple[torch.Tensor, None]:
        """校验访问序列合法性并批量计算闭合 TSP 路径的欧氏总长度。

        Args:
            dataset: 城市二维坐标，形状为 (B, N, 2)。
            pi: 城市访问顺序索引，形状为 (B, N)，每行须为 0..N-1 的全排列。

        Returns:
            (cost, None): cost 形状为 (B,)；第二项恒为 None，保持与统一问题接口一致。
        """
        expected = torch.arange(pi.size(1), device=pi.device).unsqueeze(0).expand_as(pi)
        assert (
            expected == pi.sort(dim=1).values
        ).all(), "无效路径：必须恰好包含 0 到 N-1 每个城市一次"

        # 按访问顺序重排坐标，累加相邻城市距离并补上末城市回到起点的闭合边
        d = dataset.gather(1, pi.unsqueeze(-1).expand_as(dataset))  # (B, N, 2)
        cost = (d[:, 1:] - d[:, :-1]).norm(p=2, dim=2).sum(dim=1) + (
            d[:, 0] - d[:, -1]
        ).norm(p=2, dim=-1)  # (B,)
        return cost, None

    @staticmethod
    def make_dataset(*args, **kwargs) -> "TSPDataset":
        """构造 TSP 随机实例数据集。"""
        return TSPDataset(*args, **kwargs)

    @staticmethod
    def make_state(*args, **kwargs) -> StateTSP:
        """初始化 TSP 自回归解码状态。"""
        return StateTSP.initialize(*args, **kwargs)


class TSPDataset(Dataset):
    """TSP 随机数据集，城市坐标在单位正方形 [0, 1]^2 上独立均匀采样。"""

    def __init__(self, size: int = 20, num_samples: int = 10000) -> None:
        super().__init__()
        self.data = torch.rand(num_samples, size, 2)  # (num_samples, size, 2) 均匀采样于 [0, 1]^2
        self.size = len(self.data)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]
