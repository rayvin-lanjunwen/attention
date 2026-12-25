"""TSP20 Attention Model 贪心路径与精确最优路径中文对比可视化脚本。"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import torch

from nets import AttentionModel
from problems import TSP
from scripts.eval_generalization import plot_am_vs_optimal, solve_tsp_exact
from utils import get_experiment_paths

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TSP 精确最优解与 AM 贪心路径对比可视化")
    parser.add_argument("--graph_size", type=int, default=20, help="TSP 城市节点数")
    parser.add_argument(
        "--save_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="实验产物根目录",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="模型权重路径")
    parser.add_argument("--output", type=Path, default=None, help="输出图片路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no_show", action="store_true", help="仅保存图片，不弹出交互窗口")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_paths = get_experiment_paths(args.save_dir, TSP.NAME, args.graph_size)
    ckpt_path = args.checkpoint or exp_paths.best_checkpoint(TSP.NAME, args.graph_size)
    save_path = args.output or (
        exp_paths.figures_dir / f"{TSP.NAME}{args.graph_size}_visualization.png"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model = AttentionModel(embedding_dim=128, n_encode_layers=3, n_heads=8, problem=TSP)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.set_decode_type("greedy")

    torch.manual_seed(args.seed)
    loc = torch.rand(2, args.graph_size, 2)
    with torch.no_grad():
        am_cost, _, am_pi = model(loc, return_pi=True)

    loc_np = loc.numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), dpi=160)
    for i in range(2):
        opt_len, opt_tour = solve_tsp_exact(loc_np[i])
        am_len = float(am_cost[i].item())
        gap = max(0.0, (am_len - opt_len) / opt_len * 100.0)
        print(f"样例图 {i + 1}: AM={am_len:.3f}, 最优={opt_len:.3f}, Gap={gap:.2f}%")
        plot_am_vs_optimal(
            axes[i],
            loc_np[i],
            am_pi[i].numpy(),
            opt_tour,
            f"样例图 {i + 1}（TSP{args.graph_size}）\nAM={am_len:.3f} | 最优={opt_len:.3f} (Gap={gap:.2f}%)",
        )

    fig.suptitle(
        f"TSP{args.graph_size} 求解路径对比（AM 贪心路径 vs 精确最优路径）",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    print(f"可视化图已保存至: {save_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
