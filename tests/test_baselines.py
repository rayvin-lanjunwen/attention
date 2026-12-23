"""REINFORCE 各类方差缩减基线的单元测试。"""

import torch
from torch.utils.data import DataLoader

from nets import AttentionModel
from problems import CVRP, TSP
from training import (
    BaselineDataset,
    ExponentialBaseline,
    RolloutBaseline,
    WarmupBaseline,
    train_batch,
)


def test_exponential_and_warmup_baseline() -> None:
    """验证 ExponentialBaseline 的 EMA 递推与 WarmupBaseline 的 alpha 过渡行为。"""
    # 1. 验证 ExponentialBaseline 的 EMA 更新公式
    exp_bl = ExponentialBaseline(beta=0.8)
    v1, l1 = exp_bl.eval(torch.zeros(2), torch.tensor([10.0, 10.0]))
    v2, l2 = exp_bl.eval(torch.zeros(2), torch.tensor([5.0, 5.0]))
    assert torch.allclose(v1, torch.tensor(10.0))
    assert torch.allclose(v2, torch.tensor(9.0))
    assert l1 == 0.0 and l2 == 0.0

    # 2. 验证 WarmupBaseline 的 alpha 过渡与 wrap_dataset 切换
    m = AttentionModel(embedding_dim=32, n_encode_layers=1, n_heads=4)
    rollout_bl = RolloutBaseline(
        m, TSP, graph_size=10, eval_size=16, eval_batch_size=8
    )
    wb = WarmupBaseline(rollout_bl, n_epochs=2, warmup_exp_beta=0.8)
    ds = TSP.make_dataset(size=10, num_samples=8)

    assert wb.alpha == 0.0
    assert not isinstance(wb.wrap_dataset(ds), BaselineDataset)

    wb.epoch_callback(m, epoch=0)
    assert wb.alpha == 0.5
    assert isinstance(wb.wrap_dataset(ds), BaselineDataset)

    wb.epoch_callback(m, epoch=1)
    assert wb.alpha == 1.0


def test_rollout_baseline_ttest_update() -> None:
    """验证 RolloutBaseline 的深拷贝独立性及单侧配对 t 检验触发条件。"""
    torch.manual_seed(0)
    m = AttentionModel(embedding_dim=32, n_encode_layers=1, n_heads=4)
    bl = RolloutBaseline(
        m, TSP, graph_size=10, eval_size=32, eval_batch_size=16, epoch=0
    )

    # 1. 深拷贝独立性
    assert bl.model is not m

    # 2. 相同水平不应触发更新
    bl.epoch_callback(m, epoch=1)
    assert bl.epoch == 0

    # 3. 人为模拟旧基线变差，此时候选模型显著更优，应通过 t 检验触发更新
    bl.bl_vals = bl.bl_vals + torch.linspace(4.0, 6.0, steps=len(bl.bl_vals))
    bl.mean = bl.bl_vals.mean().item()
    bl.epoch_callback(m, epoch=2)
    assert bl.epoch == 2


def test_cvrp_rollout_baseline_and_train_batch() -> None:
    """验证 CVRP 字典批次在 RolloutBaseline 预计算、DataLoader 拼装与 train_batch 中全链路打通。"""
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = AttentionModel(embedding_dim=32, n_encode_layers=1, n_heads=4, problem=CVRP)
    bl = RolloutBaseline(
        model, CVRP, graph_size=10, eval_size=16, eval_batch_size=8, epoch=0
    )

    ds = CVRP.make_dataset(size=10, num_samples=8)
    wrapped = bl.wrap_dataset(ds)
    assert isinstance(wrapped, BaselineDataset)
    batch = next(iter(DataLoader(wrapped, batch_size=4)))

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    model.set_decode_type("sampling")
    avg_cost, loss_val = train_batch(model, optimizer, bl, batch, device, max_grad_norm=1.0)
    assert avg_cost > 0
    assert torch.isfinite(torch.tensor(loss_val))