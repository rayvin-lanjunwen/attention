"""REINFORCE 单步更新、单轮训练循环与贪心验证引擎。"""

import argparse
import time
from typing import Any, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from utils import move_to

from .reinforce_baselines import Baseline, rollout
from tqdm import tqdm


def validate(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 1024,
    device: Optional[torch.device] = None,
) -> float:
    """用贪心解码评估模型在固定验证集上的平均路径长度。

    Note:
        内部调用 rollout，会将 model 置为 eval 模式与 'greedy' 解码策略。
    """
    cost = rollout(model, dataset, batch_size=batch_size, device=device)
    return cost.mean().item()


def train_batch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    baseline: Baseline,
    batch: Any,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> tuple[float, float]:
    """执行单批次 REINFORCE 策略梯度更新。

    调用前需确保 model 处于 train 模式且 decode_type 为 'sampling'。
    策略梯度目标为 E[(cost - b(x)).detach() * log_likelihood]，可选叠加基线自身损失。

    Returns:
        (avg_cost, loss_val): 当前批次的平均采样路径长度与标量训练损失。
    """
    x, bl_val = baseline.unwrap_batch(batch)
    x = move_to(x, device)
    if bl_val is not None:
        bl_val = bl_val.to(device)

    cost, log_likelihood = model(x)  # cost, log_likelihood: (B,)
    if bl_val is None:
        bl_val, bl_loss = baseline.eval(x, cost)
    else:
        bl_loss = 0.0

    # REINFORCE 优势项不参与反传，梯度仅经由策略对数似然（与可选 bl_loss）回传
    advantage = (cost - bl_val).detach()
    reinforce_loss = (advantage * log_likelihood).mean()
    loss = reinforce_loss + bl_loss

    optimizer.zero_grad()
    loss.backward()
    if max_grad_norm > 0:
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return cost.mean().item(), loss.item()


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    baseline: Baseline,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    val_dataset: Dataset,
    problem: type,
    opts: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """运行单个完整训练轮次，并返回该轮训练与验证的收敛指标字典。

    每轮在线重新采样 epoch_size 个随机问题实例（防止过拟合固定训练集），依次完成
    基线预计算、批循环策略更新、学习率调度、固定验证集贪心评估及基线轮末回调。

    Returns:
        包含 train_cost、train_loss、val_cost、lr 与 elapsed_sec 的指标字典。
    """
    start_time = time.perf_counter()
    current_lr = float(optimizer.param_groups[0]["lr"])

    # 1. 在线采样当轮训练集，并由基线按需预计算逐样本基线值
    training_dataset = baseline.wrap_dataset(
        problem.make_dataset(size=opts.graph_size, num_samples=opts.epoch_size)
    )
    training_dataloader = DataLoader(training_dataset, batch_size=opts.batch_size, shuffle=True)

    # 2. 切换为训练与采样模式，执行一轮 REINFORCE 参数更新并累计批平均指标
    model.train()
    model.set_decode_type("sampling")
    total_cost = 0.0
    total_loss = 0.0
    num_batches = len(training_dataloader)
    pbar = tqdm(training_dataloader, desc=f"Epoch {epoch}", leave=False)
    for batch in pbar:
        avg_cost, loss_val = train_batch(
            model, optimizer, baseline, batch, device, max_grad_norm=opts.max_grad_norm
        )
        total_cost += avg_cost
        total_loss += loss_val
        pbar.set_postfix({"cost": f"{avg_cost:.3f}", "loss": f"{loss_val:.3f}"})

    avg_train_cost = total_cost / max(num_batches, 1)
    avg_train_loss = total_loss / max(num_batches, 1)

    # 3. 轮末学习率衰减、固定验证集贪心评估与基线更新回调
    lr_scheduler.step()
    avg_val_cost = validate(model, val_dataset, batch_size=opts.eval_batch_size, device=device)
    baseline.epoch_callback(model, epoch)
    elapsed_sec = time.perf_counter() - start_time

    print(
        f"Epoch {epoch:03d} | val_cost:{avg_val_cost:.4f} | "
        f"train_cost:{avg_train_cost:.4f} | lr:{current_lr:.2e} | time:{elapsed_sec:.1f}s"
    )
    return {
        "train_cost": avg_train_cost,
        "train_loss": avg_train_loss,
        "val_cost": avg_val_cost,
        "lr": current_lr,
        "elapsed_sec": elapsed_sec,
    }
