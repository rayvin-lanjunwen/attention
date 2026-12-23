"""端到端小批次 REINFORCE 过拟合健全性测试。"""

import torch

from nets import AttentionModel
from problems import CVRP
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


def test_single_batch_cvrp_reinforce_overfit() -> None:
    """在固定 CVRP10 实例上跑 40 步 REINFORCE，验证贪心路径长度大幅下降并接近最优。

    将同一实例沿 batch 维复制 16 份作为并行采样批次，避免标量 ExponentialBaseline
    受不同 CVRP 实例总需求差异（跨实例方差）干扰，专注检验模型与梯度链路的收敛能力。
    """
    torch.manual_seed(42)
    device = torch.device("cpu")
    one_instance = CVRP.make_dataset(size=10, num_samples=1)[0]
    batch = {
        k: v.unsqueeze(0).expand(16, *v.shape).contiguous()
        for k, v in one_instance.items()
    }
    model = AttentionModel(embedding_dim=32, n_encode_layers=1, n_heads=4, problem=CVRP)

    # 1. 训练前的贪心路径长度
    model.eval()
    model.set_decode_type("greedy")
    with torch.no_grad():
        init_cost = model(batch)[0].mean().item()

    # 2. 在该批次上跑 40 步 REINFORCE 更新
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    baseline = ExponentialBaseline(beta=0.8)
    model.train()
    model.set_decode_type("sampling")
    for _ in range(40):
        train_batch(model, optimizer, baseline, batch, device, max_grad_norm=1.0)

    # 3. 训练后的贪心路径长度应大幅缩短，且收敛到较短的合理路线
    model.eval()
    model.set_decode_type("greedy")
    with torch.no_grad():
        final_cost = model(batch)[0].mean().item()

    assert (
        final_cost < init_cost - 1.0 and final_cost < 4.5
    ), f"CVRP 过拟合失败：训练前 {init_cost:.3f} -> 训练后 {final_cost:.3f}"
