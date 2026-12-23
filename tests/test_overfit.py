"""端到端小批次 REINFORCE 过拟合健全性测试。"""

import torch

from nets import AttentionModel
from training import ExponentialBaseline, train_batch


def test_single_batch_reinforce_overfit() -> None:
    """在固定小批次 TSP10 上跑 40 步 REINFORCE，验证贪心路径长度显著下降。"""
    torch.manual_seed(42)
    device = torch.device("cpu")
    x = torch.rand(16, 10, 2)
    model = AttentionModel(embedding_dim=32, n_encode_layers=1, n_heads=4)

    # 1. 训练前的贪心平均路径长度
    model.eval()
    model.set_decode_type("greedy")
    with torch.no_grad():
        init_cost = model(x)[0].mean().item()

    # 2. 在同一批图上跑 40 步 REINFORCE 更新
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    baseline = ExponentialBaseline(beta=0.8)
    model.train()
    model.set_decode_type("sampling")
    for _ in range(40):
        train_batch(model, optimizer, baseline, x, device, max_grad_norm=1.0)

    # 3. 训练后的贪心平均路径长度应显著缩短
    model.eval()
    model.set_decode_type("greedy")
    with torch.no_grad():
        final_cost = model(x)[0].mean().item()

    assert (
        final_cost < init_cost - 0.5
    ), f"过拟合失败：训练前 {init_cost:.3f} -> 训练后 {final_cost:.3f}"
