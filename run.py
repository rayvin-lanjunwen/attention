"""Attention Model 路由问题统一训练入口脚本。"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Optional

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

# 收敛日志 CSV 列定义
METRICS_FIELDNAMES = [
    "epoch",
    "train_cost",
    "train_loss",
    "val_cost",
    "best_val_cost",
    "lr",
    "elapsed_sec",
]


def _resolve_resume_path(resume_arg: Optional[str], default_latest: Path) -> Optional[Path]:
    """解析 --resume 参数：'auto' 指向默认 latest_ckpt.pt（若存在），其余按路径校验。"""
    if resume_arg is None:
        return None
    if resume_arg.lower() == "auto":
        return default_latest if default_latest.exists() else None
    resume_path = Path(resume_arg)
    if not resume_path.exists():
        raise FileNotFoundError(f"断点续训检查点不存在：{resume_path}")
    return resume_path


def _prepare_metrics_csv(metrics_path: Path, start_epoch: int, resumed: bool) -> None:
    """初始化或按续训轮次裁剪 metrics.csv，避免重跑时重复/丢失历史日志。"""
    if not resumed or not metrics_path.exists():
        with open(metrics_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=METRICS_FIELDNAMES)
            writer.writeheader()
        return

    # 续训模式下保留 epoch < start_epoch 的已有记录（兼容从旧检查点重跑）
    kept_rows: list[dict[str, str]] = []
    with open(metrics_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                if int(row["epoch"]) < start_epoch:
                    kept_rows.append(row)
            except (KeyError, TypeError, ValueError):
                continue

    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDNAMES)
        writer.writeheader()
        writer.writerows(kept_rows)


def _append_metrics_row(metrics_path: Path, row: dict[str, Any]) -> None:
    """向 metrics.csv 追加并立即落盘单轮训练指标。"""
    with open(metrics_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDNAMES)
        writer.writerow(row)
        f.flush()


def _save_latest_checkpoint(
    save_path: Path,
    epoch: int,
    best_val_cost: float,
    model: AttentionModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    baseline: Baseline,
    use_cuda: bool,
) -> None:
    """原子写入最新完整训练断点，防止写入中断导致检查点损坏。"""
    payload = {
        "epoch": epoch,
        "best_val_cost": best_val_cost,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "baseline": baseline.state_dict(),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if use_cuda else None,
    }
    tmp_path = save_path.with_suffix(save_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, save_path)


def run(opts: argparse.Namespace) -> None:
    """按解析后的实验配置执行完整训练、逐轮权重归档、收敛日志记录与断点续训。"""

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

    # 4. 检查是否从断点恢复，否则记录未训练时的初始验证分数
    resume_path = _resolve_resume_path(opts.resume, exp_paths.latest_checkpoint())
    resumed = resume_path is not None
    if resumed:
        assert resume_path is not None
        # 统一先加载到 CPU，由各组件 load_state_dict 自动对齐到目标设备（避免 CUDA 下误搬移 Adam step 等 CPU 状态）
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        baseline.load_state_dict(ckpt["baseline"])
        if ckpt.get("rng_state") is not None:
            torch.set_rng_state(ckpt["rng_state"].cpu())
        cuda_rng_state = ckpt.get("cuda_rng_state")
        if (
            opts.use_cuda
            and cuda_rng_state is not None
            and len(cuda_rng_state) == torch.cuda.device_count()
        ):
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_rng_state])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_cost = float(ckpt["best_val_cost"])
        print(
            f"已从断点恢复：{resume_path} | 将从 Epoch {start_epoch:03d} 继续训练 "
            f"(当前 best_val_cost={best_val_cost:.4f})"
        )
    else:
        start_epoch = 0
        best_val_cost = validate(model, val_dataset, batch_size=opts.eval_batch_size, device=device)
        print(f"初始验证集平均路径长度: {best_val_cost:.4f}")

    metrics_path = exp_paths.metrics_file()
    _prepare_metrics_csv(metrics_path, start_epoch=start_epoch, resumed=resumed)

    if start_epoch >= opts.n_epochs:
        print(
            f"断点已完成至 Epoch {start_epoch - 1:03d}，已达到目标轮数 n_epochs={opts.n_epochs}，无需继续训练。"
        )
        return

    # 5. 主训练循环：逐轮记录收敛日志、按配置保存轮次权重、刷新最佳权重并更新续训断点
    for epoch in range(start_epoch, opts.n_epochs):
        metrics = train_epoch(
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
        val_cost = metrics["val_cost"]

        if val_cost < best_val_cost:
            best_val_cost = val_cost
            best_path = exp_paths.best_checkpoint(problem.NAME, opts.graph_size)
            torch.save(model.state_dict(), best_path)
            print(f" -> 刷新最佳模型！已保存至 {best_path} (val_cost={best_val_cost:.4f})")

        # 按周期保存独立权重快照（默认 checkpoint_epochs=1，每轮都存，方便对比收敛演变）
        if opts.checkpoint_epochs > 0 and (
            (epoch + 1) % opts.checkpoint_epochs == 0 or epoch == opts.n_epochs - 1
        ):
            epoch_path = exp_paths.epoch_checkpoint(epoch)
            torch.save(model.state_dict(), epoch_path)

        # 实时追加写入收敛日志 CSV
        _append_metrics_row(
            metrics_path,
            {
                "epoch": epoch,
                "train_cost": f"{metrics['train_cost']:.6f}",
                "train_loss": f"{metrics['train_loss']:.6f}",
                "val_cost": f"{val_cost:.6f}",
                "best_val_cost": f"{best_val_cost:.6f}",
                "lr": f"{metrics['lr']:.8g}",
                "elapsed_sec": f"{metrics['elapsed_sec']:.3f}",
            },
        )

        # 每轮结束原子更新最新断点（供云端意外中断后 --resume 续训）
        _save_latest_checkpoint(
            save_path=exp_paths.latest_checkpoint(),
            epoch=epoch,
            best_val_cost=best_val_cost,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            baseline=baseline,
            use_cuda=opts.use_cuda,
        )


if __name__ == "__main__":
    opts = get_options()
    run(opts)
