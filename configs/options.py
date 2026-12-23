import argparse
from typing import Optional

import torch


def get_options(args: Optional[list[str]] = None) -> argparse.Namespace:
    """解析并返回 TSP Attention Model 的全部超参数配置。"""

    # 1. 创建解析器
    parser = argparse.ArgumentParser(description="Attention Model for TSP")

    # 2. 问题和数据
    parser.add_argument(
        "--problem",
        type=str,
        default="tsp",
        choices=["tsp"],
        help="组合优化问题类型（后续可扩展 cvrp 等）",
    )
    parser.add_argument("--graph_size", type=int, default=20, help="TSP城市节点数")
    parser.add_argument("--batch_size", type=int, default=512, help="训练批次大小")
    parser.add_argument("--epoch_size", type=int, default=1280000, help="每个Epoch为512*2500步")
    parser.add_argument("--val_size", type=int, default=10000, help="验证集样本数")

    # 3. 模型参数
    parser.add_argument("--embedding_dim", type=int, default=128, help="嵌入维度")
    parser.add_argument("--n_encode_layers", type=int, default=3, help="编码器层数")
    parser.add_argument("--n_heads", type=int, default=8, help="多头注意力头数")
    parser.add_argument("--tanh_clipping", type=float, default=10.0, help="Tanh裁剪值")
    parser.add_argument(
        "--normalization",
        type=str,
        default="batch",
        choices=["batch", "instance"],
        help="归一化类型",
    )

    # 4. 优化器参数
    parser.add_argument("--lr_model", type=float, default=1e-4, help="模型学习率")
    parser.add_argument("--lr_decay", type=float, default=1.0, help="学习率衰减率")
    parser.add_argument("--n_epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--eval_batch_size", type=int, default=1024, help="评估时的批次大小")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子")
    parser.add_argument("--no_cuda", action="store_true", help="禁用CUDA")

    # 5. 基线参数
    parser.add_argument(
        "--baseline",
        type=str,
        default="rollout",
        choices=["rollout", "exponential", "none"],
        help="基线类型",
    )
    parser.add_argument("--bl_alpha", type=float, default=0.05, help="Rollout基线的显著性水平")
    parser.add_argument("--bl_warmup_epochs", type=int, default=1, help="Warmup基线的预热轮数")
    parser.add_argument("--exp_beta", type=float, default=0.8, help="指数滑动平均系数")

    # 6. 保存路径（实际按 <save_dir>/<problem>/<problem><graph_size>/{checkpoints,logs,figures} 组织）
    parser.add_argument("--save_dir", type=str, default="outputs", help="实验产物根目录")

    # 7. 解析与校验
    opts = parser.parse_args(args)
    opts.use_cuda = torch.cuda.is_available() and not opts.no_cuda
    assert opts.epoch_size % opts.batch_size == 0, "epoch_size必须是batch_size的整数倍"
    return opts
