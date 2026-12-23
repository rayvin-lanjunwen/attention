"""随机路径与 Attention Model 贪心路径对比可视化脚本。"""

import argparse
from pathlib import Path
import sys

# 支持以 `python scripts/visualize_tsp.py` 方式直接运行时导入项目根目录模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import torch

from nets import AttentionModel
from problems import TSP
from utils import get_experiment_paths, plot_tour


def parse_args() -> argparse.Namespace:
    """解析路径对比可视化脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description="TSP 路径对比可视化")
    parser.add_argument("--graph_size", type=int, default=20, help="TSP 城市节点数")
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
        help="模型权重路径（默认读取对应问题与规模下的最佳权重）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出图片路径（默认保存至对应规模的 figures 目录）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no_show", action="store_true", help="仅保存图片，不弹出交互窗口")
    return parser.parse_args()


def main() -> None:
    """加载训练好的 TSP 权重，对比随机路径与模型贪心路径。"""
    args = parse_args()
    exp_paths = get_experiment_paths(args.save_dir, TSP.NAME, args.graph_size)
    ckpt_path = args.checkpoint or exp_paths.best_checkpoint(TSP.NAME, args.graph_size)
    save_path = args.output or (
        exp_paths.figures_dir / f"{TSP.NAME}{args.graph_size}_visualization.png"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 按默认训练结构 (d=128, L=3, H=8) 加载权重（映射到本机 CPU）
    model = AttentionModel(embedding_dim=128, n_encode_layers=3, n_heads=8, problem=TSP)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.set_decode_type("greedy")

    # 2. 随机生成 2 张未见过的 TSP 地图
    torch.manual_seed(args.seed)
    loc = torch.rand(2, args.graph_size, 2)

    # 3. 模型贪心求解 vs 随机路径
    with torch.no_grad():
        am_cost, _, am_pi = model(loc, return_pi=True)

    rand_pi = torch.stack([torch.randperm(args.graph_size) for _ in range(2)])
    rand_cost, _ = TSP.get_costs(loc, rand_pi)

    # 4. 画出 2x2 对比图（左：随机路径；右：Attention Model）
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for i in range(2):
        plot_tour(
            axes[i, 0],
            loc[i],
            rand_pi[i],
            f"Map {i + 1} - Random Tour (length = {rand_cost[i].item():.3f})",
        )
        plot_tour(
            axes[i, 1],
            loc[i],
            am_pi[i],
            f"Map {i + 1} - Attention Model (length = {am_cost[i].item():.3f})",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"可视化图已保存至: {save_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
