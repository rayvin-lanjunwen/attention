"""Attention Model 路由问题统一训练入口脚本。"""

import argparse
import json

import torch

from configs import get_options
from nets import AttentionModel
from problems import CVRP, TSP
from training import (
    Baseline,
    ExponentialBaseline,
    NoBaseline,
    RolloutBaseline,
    WarmupBaseline,
    train_epoch,
    validate,
)
from utils import get_experiment_paths

# 支持的组合优化问题注册表
PROBLEMS = {
    "tsp": TSP,
    "cvrp": CVRP,
}


def run(opts: argparse.Namespace) -> None:
    """按解析后的实验配置执行完整训练、贪心验证与最佳权重归档流程。"""

    # 固定随机种子并选择运行设备
    torch.manual_seed(opts.seed)
    if opts.use_cuda:
        torch.cuda.manual_seed_all(opts.seed)
    device = torch.device("cuda:0" if opts.use_cuda else "cpu")
    print(f"使用设备：{device}")

    # 1. 初始化问题、实验输出目录（保存超参数快照）与模型
    problem = PROBLEMS[opts.problem]
    exp_paths = get_experiment_paths(opts.save_dir, problem.NAME, opts.graph_size).ensure_dirs()
    with open(exp_paths.exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(opts), f, indent=2, ensure_ascii=False)

    model = AttentionModel(
        embedding_dim=opts.embedding_dim,
        n_encode_layers=opts.n_encode_layers,
        tanh_clipping=opts.tanh_clipping,
        n_heads=opts.n_heads,
        normalization=opts.normalization,
        problem=problem,
    ).to(device)

    # 2. 构造 REINFORCE 方差缩减基线（Rollout 基线可按配置外包 Warmup 预热阶段）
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

    # 3. 初始化优化器、指数学习率调度器与固定验证集
    optimizer = torch.optim.Adam(model.parameters(), lr=opts.lr_model)
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=opts.lr_decay)
    val_dataset = problem.make_dataset(size=opts.graph_size, num_samples=opts.val_size)

    # 4. 记录未训练时的初始验证分数，作为最佳成绩基准
    best_val_cost = validate(model, val_dataset, batch_size=opts.eval_batch_size, device=device)
    print(f"初始验证集平均路径长度: {best_val_cost:.4f}")

    # 5. 主训练循环：每轮评估固定验证集，刷新最佳成绩即保存模型权重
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
            save_path = exp_paths.best_checkpoint(problem.NAME, opts.graph_size)
            torch.save(model.state_dict(), save_path)
            print(f" -> 刷新最佳模型！已保存至 {save_path} (val_cost={best_val_cost:.4f})")


if __name__ == "__main__":
    opts = get_options()
    run(opts)
