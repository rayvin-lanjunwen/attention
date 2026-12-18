import torch
from problems.state_tsp import StateTSP


def test_state_tsp_closed_tour():
    loc = torch.tensor(
        [
            [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 4.0]],  # 地图 0：周长 14.0
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],  # 地图 1：周长 4.0
        ]
    )
    state = StateTSP.initialize(loc)
    assert not state.all_finished()
    assert state.get_mask().sum().item() == 0  # 初始状态没有访问过任何城市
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
