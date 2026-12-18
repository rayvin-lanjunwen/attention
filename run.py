import argparse
import os

import torch

from nets import AttentionModel
from options import get_options
from problems import TSP
from reinforce_baselines import (
    Baseline,
    ExponentialBaseline,
    NoBaseline,
    RolloutBaseline,
    WarmupBaseline,
)
from train import train_epoch, validate


def run(opts: argparse.Namespace) -> None:
    """运行训练和验证流程"""

    # 随机种子与设备
    torch.manual_seed(opts.seed)
    if opts.use_cuda:
        torch.cuda.manual_seed_all(opts.seed)
    device = torch.device("cuda:0" if opts.use_cuda else "cpu")
    print(f"使用设备：{device}")
    os.makedirs(opts.save_dir, exist_ok=True)

    # 1. 初始化问题与模型
    problem = TSP
    model = AttentionModel(
        embedding_dim=opts.embedding_dim,
        n_encode_layers=opts.n_encode_layers,
        tanh_clipping=opts.tanh_clipping,
        n_heads=opts.n_heads,
        normalization=opts.normalization,
        problem=problem,
    ).to(device)

    # 2. 构造基线
    if opts.baseline == "rollout":
        baseline: Baseline = RolloutBaseline(
            model,
            problem,
            graph_size=opts.graph_size,
            eval_size=opts.val_size,
            eval_batch_size=opts.eval_batch_size,
            bl_alpha=opts.bl_alpha,
        )
        if opts.bl_warmup_epochs > 0:
            baseline = WarmupBaseline(
                baseline, n_epochs=opts.bl_warmup_epochs, warmup_exp_beta=opts.exp_beta
            )
    elif opts.baseline == "exponential":
        baseline = ExponentialBaseline(beta=opts.exp_beta)
    else:
        baseline = NoBaseline()

    # 3. 优化器、学习率调度器与固定验证集
    optimizer = torch.optim.Adam(model.parameters(), lr=opts.lr_model)
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=opts.lr_decay)
    val_dataset = problem.make_dataset(size=opts.graph_size, num_samples=opts.val_size)

    # 4. 记录未训练时的初始验证分数
    best_val_cost = validate(model, val_dataset, batch_size=opts.eval_batch_size, device=device)
    print(f"初始验证集平均路径长度: {best_val_cost:.4f}")

    # 5. 主训练循环和刷新最佳权重即保存
    for epoch in range(opts.n_epochs):
        val_cost = train_epoch(
            model,
            optimizer,
            baseline,
            lr_scheduler,
            epoch,
            val_dataset,
            problem,
            opts,
            device,
        )
        if val_cost < best_val_cost:
            best_val_cost = val_cost
            save_path = os.path.join(opts.save_dir, f"best_tsp{opts.graph_size}.pt")
            torch.save(model.state_dict(), save_path)
            print(f" -> 刷新最佳模型！已保存至 {save_path} (val_cost={best_val_cost:.4f})")


if __name__ == "__main__":
    opts = get_options()
    run(opts)
