"""TSP 跨规模零样本泛化评估与可视化脚本。"""

import argparse
from pathlib import Path
import sys

# 支持以 `python scripts/eval_generalization.py` 方式直接运行时导入项目根目录模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import torch

from nets import AttentionModel
from problems import TSP
from utils import get_experiment_paths, plot_tour


def parse_args() -> argparse.Namespace:
    """解析跨规模泛化评估脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description="TSP 跨规模零样本泛化评估与可视化")
    parser.add_argument("--train_size", type=int, default=20, help="训练所用 TSP 规模")
    parser.add_argument(
        "--eval_sizes",
        type=int,
        nargs="+",
        default=[10, 20, 30, 40, 50],
        help="待评估的目标规模列表",
    )
    parser.add_argument("--num_samples", type=int, default=100, help="每个规模的评估样本数")
    parser.add_argument(
        "--save_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="实验产物根目录",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="模型权重路径（默认读取 train_size 对应的最佳权重）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出图片路径（默认保存至 train_size 对应的 figures 目录）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no_show", action="store_true", help="仅保存图片，不弹出交互窗口")
    return parser.parse_args()


def main() -> None:
    """用指定规模训练的权重，进行跨规模零样本泛化测试并绘图。"""
    args = parse_args()
    exp_paths = get_experiment_paths(args.save_dir, TSP.NAME, args.train_size)
    ckpt_path = args.checkpoint or exp_paths.best_checkpoint(TSP.NAME, args.train_size)
    save_path = args.output or (exp_paths.figures_dir / "tsp_generalization.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 按默认训练结构 (d=128, L=3, H=8) 加载权重并切换至贪心评估模式
    model = AttentionModel(embedding_dim=128, n_encode_layers=3, n_heads=8, problem=TSP)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.set_decode_type("greedy")

    # 2. 准备画布与随机种子
    sizes = args.eval_sizes
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.4 * len(sizes), 4.5))
    if len(sizes) == 1:
        axes = [axes]
    torch.manual_seed(args.seed)

    print(f"规模 | 随机平均长度 | TSP{args.train_size} 模型平均长度 ({args.num_samples}张图)")
    print("-" * 56)

    # 3. 逐规模批量零样本推理：打印全样本平均长度，并绘制各规模首张样例图的贪心路径
    for idx, n in enumerate(sizes):
        batch = torch.rand(args.num_samples, n, 2)  # (num_samples, n, 2)
        with torch.no_grad():
            am_costs, _, am_pis = model(batch, return_pi=True)

        rand_pis = torch.stack([torch.randperm(n) for _ in range(args.num_samples)])
        rand_costs, _ = TSP.get_costs(batch, rand_pis)

        print(f"TSP{n:<2d} | {rand_costs.mean().item():12.3f} | {am_costs.mean().item():.3f}")

        plot_tour(
            axes[idx],
            batch[0],
            am_pis[0],
            f"TSP{n} (len={am_costs[0].item():.3f})",
            linewidth=1.8,
            markersize=5.0,
            start_size=160.0,
            title_fontsize=11.0,
            legend_fontsize=8.0,
        )

    # 4. 保存并按需展示跨规模泛化汇总图
    fig.suptitle(
        f"Zero-Shot Generalization of TSP{args.train_size}-Trained Attention Model",
        fontsize=14,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n跨规模泛化图已保存至: {save_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
