import argparse
from typing import Any, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from .reinforce_baselines import Baseline, rollout
from tqdm import tqdm


def validate(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 1024,
    device: Optional[torch.device] = None,
) -> float:
    """用贪心模式评估模型在固定验证集 dataset 上的平均路径长度"""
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
    """训练一个批次"""
    x, bl_val = baseline.unwrap_batch(batch)
    x = x.to(device)
    if bl_val is not None:
        bl_val = bl_val.to(device)
    cost, log_likelihood = model(x)
    if bl_val is None:
        bl_val, bl_loss = baseline.eval(x, cost)
    else:
        bl_loss = 0.0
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
) -> float:
    """训练一个 epoch"""
    training_dataset = baseline.wrap_dataset(
        problem.make_dataset(size=opts.graph_size, num_samples=opts.epoch_size)
    )
    training_dataloader = DataLoader(training_dataset, batch_size=opts.batch_size, shuffle=True)
    model.train()
    model.set_decode_type("sampling")
    pbar = tqdm(training_dataloader, desc=f"Epoch {epoch}", leave=False)
    for batch in pbar:
        avg_cost, loss_val = train_batch(
            model, optimizer, baseline, batch, device, max_grad_norm=opts.max_grad_norm
        )
        pbar.set_postfix({"cost": f"{avg_cost:.3f}", "loss": f"{loss_val:.3f}"})
    lr_scheduler.step()
    avg_val_cost = validate(model, val_dataset, batch_size=opts.eval_batch_size, device=device)
    baseline.epoch_callback(model, epoch)
    print(f"Epoch {epoch} | val_cost:{avg_val_cost:.4f}")
    return avg_val_cost
