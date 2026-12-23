"""CVRP 问题定义、数据集、状态机转移与代价一致性的单元测试。"""

import pytest
import torch
from torch.utils.data import DataLoader

from problems import CVRP, StateCVRP


def test_cvrp_dataset_and_dataloader() -> None:
    """验证 CVRPDataset 数值分布、批加载形状及自定义容量参数校验。"""
    ds = CVRP.make_dataset(size=20, num_samples=32)
    assert len(ds) == 32
    assert (ds.depot >= 0).all() and (ds.depot <= 1).all()
    assert (ds.loc >= 0).all() and (ds.loc <= 1).all()
    assert (ds.demand >= 1.0 / 30.0 - 1e-6).all() and (
        ds.demand <= 9.0 / 30.0 + 1e-6
    ).all()

    batch = next(iter(DataLoader(ds, batch_size=8)))
    assert batch["depot"].shape == (8, 2)
    assert batch["loc"].shape == (8, 20, 2)
    assert batch["demand"].shape == (8, 20)

    # 非默认规模未传 capacity 时应抛 ValueError
    with pytest.raises(ValueError):
        CVRP.make_dataset(size=15, num_samples=4)

    # 手动传入 capacity 后应正常生成
    ds_custom = CVRP.make_dataset(size=15, num_samples=4, capacity=25.0)
    assert ds_custom.loc.shape == (4, 15, 2)
    assert (ds_custom.demand <= 9.0 / 25.0 + 1e-6).all()


def test_state_cvrp_mask_and_capacity() -> None:
    """验证 StateCVRP 仓库防死循环、超载屏蔽、回仓清零、完工解锁及闭合里程。"""
    inp = {
        "depot": torch.tensor([[0.0, 0.0]]),
        "loc": torch.tensor([[[3.0, 0.0], [0.0, 4.0]]]),
        "demand": torch.tensor([[0.6, 0.6]]),
    }
    state = StateCVRP.initialize(inp)
    assert not state.all_finished()
    assert torch.equal(state.get_mask(), torch.tensor([[[True, False, False]]]))

    # 第 1 步：去客户 1 -> 已用容量 0.6，客户 2 超载被屏蔽，只能回仓库 0
    state = state.update(torch.tensor([1], dtype=torch.long))
    assert torch.allclose(state.used_capacity, torch.tensor([[0.6]]))
    assert torch.equal(state.get_mask(), torch.tensor([[[False, True, True]]]))

    # 第 2 步：回仓库 0 -> 载重清零，仓库再锁防死循环，客户 2 解锁
    state = state.update(torch.tensor([0], dtype=torch.long))
    assert torch.allclose(state.used_capacity, torch.tensor([[0.0]]))
    assert torch.equal(state.get_mask(), torch.tensor([[[True, True, False]]]))

    # 第 3 步：去客户 2 -> 所有客户送完，仓库 0 解锁以便等待同批次其他样本
    state = state.update(torch.tensor([2], dtype=torch.long))
    assert state.all_finished()
    assert torch.equal(state.get_mask(), torch.tensor([[[False, True, True]]]))

    final_cost = state.get_final_cost()
    assert final_cost.shape == (1, 1)
    assert torch.allclose(final_cost, torch.tensor([[14.0]]))


def test_cvrp_get_costs_valid_and_invalid() -> None:
    """验证 CVRP.get_costs 多趟计费、末尾补零不变性，以及 4 类非法路径拦截。"""
    inp = {
        "depot": torch.tensor([[0.0, 0.0]]),
        "loc": torch.tensor([[[3.0, 0.0], [0.0, 4.0]]]),
        "demand": torch.tensor([[0.6, 0.6]]),
    }
    expected = torch.tensor([14.0])

    # 正常两趟与末尾补 0 对齐，总里程应完全一致
    for tour in ([[1, 0, 2]], [[1, 0, 2, 0, 0]]):
        cost, mask = CVRP.get_costs(inp, torch.tensor(tour, dtype=torch.long))
        assert torch.allclose(cost, expected)
        assert mask is None

    # 依次测试：超载、重复访问客户、漏访客户、步数不足
    for bad_tour in ([[1, 2]], [[1, 1, 0, 2]], [[1, 0, 0]], [[1]]):
        with pytest.raises(AssertionError):
            CVRP.get_costs(inp, torch.tensor(bad_tour, dtype=torch.long))


def test_state_and_problem_cost_match() -> None:
    """随机模拟真实多图异步解码，验证 StateCVRP 与 CVRP.get_costs 结果完全一致。"""
    torch.manual_seed(42)
    ds = CVRP.make_dataset(size=20, num_samples=8)
    batch = next(iter(DataLoader(ds, batch_size=8)))

    state = CVRP.make_state(batch)
    pi_list: list[torch.Tensor] = []
    while not state.all_finished():
        mask = state.get_mask().squeeze(1)  # (B, N + 1)
        probs = (~mask).float()  # 合法动作权重为 1，非法为 0
        selected = torch.multinomial(probs, num_samples=1).squeeze(1)  # (B,)
        state = state.update(selected)
        pi_list.append(selected)

    pi = torch.stack(pi_list, dim=1)  # (B, L)
    cost_problem, _ = CVRP.get_costs(batch, pi)  # (B,)
    cost_state = state.get_final_cost().squeeze(-1)  # (B,)

    assert torch.allclose(cost_problem, cost_state, atol=1e-5)