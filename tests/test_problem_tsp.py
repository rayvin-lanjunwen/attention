"""TSP 问题定义、数据集与状态机代价一致性的单元测试。"""

import pytest
import torch
from torch.utils.data import DataLoader
from problems import TSP


def test_tsp_dataset_and_dataloader() -> None:
    """验证 TSPDataset 坐标范围、单样本尺寸及 DataLoader 批加载形状。"""
    ds = TSP.make_dataset(size=20, num_samples=32)
    assert len(ds) == 32
    assert ds[0].shape == (20, 2)
    assert (ds.data >= 0).all() and (
        ds.data <= 1
    ).all(), "数据集中的城市坐标应在 [0, 1] 范围内"
    batch = next(iter(DataLoader(ds, batch_size=8)))
    assert batch.shape == (8, 20, 2), "批次形状应为 (batch_size, num_cities, 2)"


def test_get_costs_invariance_and_invalid() -> None:
    """验证 TSP.get_costs 对起点平移与反向遍历的不变性，以及对非法路径的拦截。"""
    loc = torch.tensor(
        [[[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 4.0]]]
    )  # (1, 4, 2)，周长 14.0
    expected = torch.tensor([14.0])

    # 用 for 循环依次测 3 条等价路径：正常、换起点平移、反向走
    for tour in ([[0, 1, 2, 3]], [[2, 3, 0, 1]], [[0, 3, 2, 1]]):
        pi = torch.tensor(tour, dtype=torch.long)
        cost, mask = TSP.get_costs(loc, pi)
        assert torch.allclose(cost, expected)
        assert mask is None

    # 故意传含重复城市 0 的非法路径，确认会被 assert 拦截
    invalid_pi = torch.tensor([[0, 0, 2, 3]], dtype=torch.long)
    with pytest.raises(AssertionError):
        TSP.get_costs(loc, invalid_pi)


def test_state_and_problem_cost_match() -> None:
    """验证 StateTSP 逐步累计闭合代价与 TSP.get_costs 批量计算结果一致。"""
    loc = torch.rand(4, 20, 2)
    pi = torch.stack([torch.randperm(20) for _ in range(4)])  # (4, 20)

    # 方法 A：TSP.get_costs 一次性批量算
    cost_problem, _ = TSP.get_costs(loc, pi)  # (4,)

    # 方法 B：StateTSP 一步步走完 20 步再结算
    state = TSP.make_state(loc)
    for t in range(20):
        state = state.update(pi[:, t])
    cost_state = state.get_final_cost().squeeze(-1)  # (4, 1) -> (4,)

    assert torch.allclose(cost_problem, cost_state, atol=1e-5)
