"""逐轮权重保存、metrics.csv 收敛日志与断点续训 (--resume) 端到端单元测试。"""

import csv
from pathlib import Path

import torch

from configs import get_options
from nets import AttentionModel
from problems import CVRP
from run import METRICS_FIELDNAMES, run
from utils import get_experiment_paths


def test_cvrp_epoch_checkpoints_metrics_and_resume(tmp_path: Path) -> None:
    """验证 CVRP 训练能逐轮保存权重与 CSV 日志，并在 --resume auto 续训后无缝衔接。"""
    base_args = [
        "--problem",
        "cvrp",
        "--graph_size",
        "10",
        "--batch_size",
        "16",
        "--epoch_size",
        "32",
        "--val_size",
        "16",
        "--eval_batch_size",
        "16",
        "--bl_warmup_epochs",
        "1",
        "--embedding_dim",
        "32",
        "--n_encode_layers",
        "1",
        "--n_heads",
        "4",
        "--lr_decay",
        "0.95",
        "--seed",
        "123",
        "--no_cuda",
        "--save_dir",
        str(tmp_path),
    ]

    # 1. 第一阶段：从头跑 2 轮（覆盖 Epoch 0 Warmup EMA + Epoch 1 Rollout 基线）
    opts_part1 = get_options(base_args + ["--n_epochs", "2"])
    run(opts_part1)

    exp_paths = get_experiment_paths(tmp_path, "cvrp", 10)
    assert exp_paths.epoch_checkpoint(0).exists()
    assert exp_paths.epoch_checkpoint(1).exists()
    assert exp_paths.latest_checkpoint().exists()
    assert exp_paths.metrics_file().exists()

    # 独立轮次权重包应可直接加载进新模型做推理
    reloaded = AttentionModel(embedding_dim=32, n_encode_layers=1, n_heads=4, problem=CVRP)
    reloaded.load_state_dict(
        torch.load(exp_paths.epoch_checkpoint(1), map_location="cpu", weights_only=True)
    )

    with open(exp_paths.metrics_file(), "r", newline="", encoding="utf-8") as f:
        rows_part1 = list(csv.DictReader(f))
    assert len(rows_part1) == 2
    assert list(rows_part1[0].keys()) == METRICS_FIELDNAMES
    assert [int(r["epoch"]) for r in rows_part1] == [0, 1]

    # 验证断点检查点内部状态完整
    ckpt_part1 = torch.load(exp_paths.latest_checkpoint(), map_location="cpu", weights_only=True)
    assert ckpt_part1["epoch"] == 1
    assert ckpt_part1["lr_scheduler"]["last_epoch"] == 2
    assert ckpt_part1["baseline"]["alpha"] == 1.0

    # 2. 第二阶段：使用 --resume auto 续训至总共 4 轮（应从 Epoch 2 继续，保留 Epoch 0~1 日志）
    opts_part2 = get_options(base_args + ["--n_epochs", "4", "--resume", "auto"])
    run(opts_part2)

    for ep in range(4):
        assert exp_paths.epoch_checkpoint(ep).exists()

    with open(exp_paths.metrics_file(), "r", newline="", encoding="utf-8") as f:
        rows_part2 = list(csv.DictReader(f))
    assert len(rows_part2) == 4
    assert [int(r["epoch"]) for r in rows_part2] == [0, 1, 2, 3]
    # Epoch 0~1 的历史日志应完整保留，不能被续训覆盖或清空
    assert rows_part2[:2] == rows_part1
    # 确认学习率调度在续训后继续按 gamma=0.95 衰减
    lr_ep1 = float(rows_part2[1]["lr"])
    lr_ep2 = float(rows_part2[2]["lr"])
    assert abs(lr_ep2 - lr_ep1 * 0.95) < 1e-8

    # 3. 已完成全部轮数后再调 --resume auto 应安全退出且不重复写日志
    opts_done = get_options(base_args + ["--n_epochs", "4", "--resume", "auto"])
    run(opts_done)
    with open(exp_paths.metrics_file(), "r", newline="", encoding="utf-8") as f:
        rows_after_done = list(csv.DictReader(f))
    assert len(rows_after_done) == 4
