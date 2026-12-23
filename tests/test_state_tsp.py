"""StateTSP 状态转移、掩码维护与闭合路径结算单元测试。"""

import torch
from problems.tsp import StateTSP


def test_state_tsp_closed_tour():
    """验证 StateTSP 逐步更新掩码、首步不累计路程及末步闭合周长计算。"""
    loc = torch.tensor(
        [
            [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 4.0]],  # 地图 0：周长 14.0
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],  # 地图 1：周长 4.0
        ]
    )
    state = StateTSP.initialize(loc)
    assert not state.all_finished()
    assert state.get_mask().sum().item() == 0  # 初始状态没有访问过任何城市

    # 地图 0 按 0->1->2->3 访问，地图 1 按 2->3->0->1 访问
    actions = [[0, 2], [1, 3], [2, 0], [3, 1]]
    for step, action in enumerate(actions, start=1):
        state = state.update(torch.tensor(action, dtype=torch.long))
        if step == 1:
            assert torch.allclose(state.lengths, torch.zeros(2, 1))
        assert state.get_mask().sum().item() == 2 * step
    assert state.all_finished()
    final_cost = state.get_final_cost()
    expected = torch.tensor([[14.0], [4.0]])
    assert final_cost.shape == (2, 1)
    assert torch.allclose(final_cost, expected)
