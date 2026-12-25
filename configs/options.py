"""Attention Model 训练与实验的命令行超参数解析与校验。"""

import argparse
from typing import Optional

import torch


def get_options(args: Optional[list[str]] = None) -> argparse.Namespace:
    """解析并校验 Attention Model 训练与评估的全部超参数配置。

    默认超参数对齐 Kool et al. (ICLR 2019) 的 TSP20 标准配置。
    """

    # 1. 创建解析器
    parser = argparse.ArgumentParser(description="Attention Model for Routing Problems")

    # 2. 问题和数据
    parser.add_argument(
        "--problem",
        type=str,
        default="tsp",
        choices=["tsp", "cvrp"],
        help="组合优化问题类型（tsp 或 cvrp）",
    )
    parser.add_argument(
        "--graph_size",
        type=int,
        default=20,
        help="问题图规模（TSP 为城市节点数，CVRP 为客户节点数）",
    )
    parser.add_argument("--batch_size", type=int, default=512, help="训练批次大小")
    parser.add_argument(
        "--epoch_size",
        type=int,
        default=1280000,
        help="每个 epoch 采样的训练样本数（默认 512×2500=1280000，对应 2500 个 batch）",
    )
    parser.add_argument("--val_size", type=int, default=10000, help="固定验证集样本数")

    # 3. 模型参数
    parser.add_argument("--embedding_dim", type=int, default=128, help="节点嵌入维度 D")
    parser.add_argument("--n_encode_layers", type=int, default=3, help="图注意力编码器层数 L")
    parser.add_argument("--n_heads", type=int, default=8, help="多头注意力头数 H")
    parser.add_argument(
        "--tanh_clipping",
        type=float,
        default=10.0,
        help="解码器指针 logits 的 Tanh 裁剪幅度 C（<=0 表示不裁剪）",
    )
    parser.add_argument(
        "--normalization",
        type=str,
        default="batch",
        choices=["batch", "instance"],
        help="编码器归一化类型（batch 或 instance）",
    )

    # 4. 优化器与运行环境参数
    parser.add_argument("--lr_model", type=float, default=1e-4, help="Adam 初始学习率")
    parser.add_argument(
        "--lr_decay", type=float, default=1.0, help="每轮结束后的指数学习率衰减系数 gamma"
    )
    parser.add_argument("--n_epochs", type=int, default=100, help="总训练轮数")
    parser.add_argument(
        "--max_grad_norm", type=float, default=1.0, help="梯度 L2 范数裁剪上限（<=0 表示不裁剪）"
    )
    parser.add_argument("--eval_batch_size", type=int, default=1024, help="验证与 rollout 批次大小")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子")
    parser.add_argument("--no_cuda", action="store_true", help="强制使用 CPU，禁用 CUDA")

    # 5. 基线参数
    parser.add_argument(
        "--baseline",
        type=str,
        default="rollout",
        choices=["rollout", "exponential", "none"],
        help="REINFORCE 方差缩减基线类型",
    )
    parser.add_argument(
        "--bl_alpha",
        type=float,
        default=0.05,
        help="Rollout 基线更新的单侧配对 t 检验显著性水平",
    )
    parser.add_argument(
        "--bl_warmup_epochs",
        type=int,
        default=1,
        help="Rollout 基线的 Warmup 预热轮数（0 表示不预热）",
    )
    parser.add_argument(
        "--exp_beta",
        type=float,
        default=0.8,
        help="Exponential 基线（及 Warmup 阶段）的 EMA 平滑系数",
    )

    # 6. 保存路径与断点续训（实际按 <save_dir>/<problem>/<problem><graph_size>/{checkpoints,logs,figures} 组织）
    parser.add_argument("--save_dir", type=str, default="outputs", help="实验产物根目录")
    parser.add_argument(
        "--checkpoint_epochs",
        type=int,
        default=1,
        help="每隔多少个 epoch 保存一次独立权重快照 epoch_XXX.pt（1 表示每轮都存，0 表示仅存 best 与 latest）",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="断点续训检查点路径（传入 latest_ckpt.pt 路径，或传 'auto' 自动从当前实验目录恢复）",
    )

    # 7. 解析与校验
    opts = parser.parse_args(args)
    opts.use_cuda = torch.cuda.is_available() and not opts.no_cuda
    assert opts.epoch_size % opts.batch_size == 0, "epoch_size必须是batch_size的整数倍"
    assert opts.checkpoint_epochs >= 0, "checkpoint_epochs 必须为非负整数"
    return opts
