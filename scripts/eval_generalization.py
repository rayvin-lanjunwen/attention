"""TSP 跨规模零样本泛化评估与中文可视化脚本（含 DFJ-HiGHS 精确最优解与红线叠加对比）。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

# 支持以 `python scripts/eval_generalization.py` 方式直接运行时导入项目根目录模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
import torch

from nets import AttentionModel
from problems import TSP
from utils import get_experiment_paths

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def solve_tsp_exact(coords_np: np.ndarray) -> tuple[float, list[int]]:
    """使用 DFJ 懒惰子回路消除 + HiGHS MILP 求解二维欧氏 TSP 精确最优解。"""
    n = len(coords_np)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = len(edges)
    edge_idx = {e: k for k, e in enumerate(edges)}
    c = np.array([np.linalg.norm(coords_np[i] - coords_np[j]) for i, j in edges], dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for k, (i, j) in enumerate(edges):
        rows.extend([i, j])
        cols.extend([k, k])
        vals.extend([1.0, 1.0])
    A_eq = csc_matrix((vals, (rows, cols)), shape=(n, m))
    b_eq = np.full(n, 2.0)

    subtour_rows: list[np.ndarray] = []
    subtour_ub: list[float] = []
    integrality = np.ones(m)
    bounds = Bounds(0.0, 1.0)

    while True:
        constraints = [LinearConstraint(A_eq, b_eq, b_eq)]
        if subtour_rows:
            A_sub = csc_matrix(np.vstack(subtour_rows))
            constraints.append(LinearConstraint(A_sub, -np.inf, np.array(subtour_ub)))
        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
        if not res.success:
            raise RuntimeError(f"HiGHS MILP 求解失败: {res.message}")
        x = res.x
        adj: list[list[int]] = [[] for _ in range(n)]
        for k, (i, j) in enumerate(edges):
            if x[k] > 0.5:
                adj[i].append(j)
                adj[j].append(i)
        visited = [False] * n
        comps: list[list[int]] = []
        for s in range(n):
            if not visited[s]:
                comp: list[int] = []
                cur, prev = s, -1
                while True:
                    visited[cur] = True
                    comp.append(cur)
                    nxts = [u for u in adj[cur] if u != prev]
                    if not nxts or visited[nxts[0]]:
                        break
                    prev, cur = cur, nxts[0]
                comps.append(comp)
        if len(comps) == 1:
            return float(res.fun), comps[0]
        for comp in comps:
            if len(comp) < n:
                row = np.zeros(m, dtype=np.float64)
                for a in range(len(comp)):
                    for b in range(a + 1, len(comp)):
                        u, v = comp[a], comp[b]
                        if u > v:
                            u, v = v, u
                        row[edge_idx[(u, v)]] = 1.0
                subtour_rows.append(row)
                subtour_ub.append(float(len(comp) - 1))


def plot_am_vs_optimal(
    ax: plt.Axes,
    coords: np.ndarray,
    am_tour: np.ndarray,
    opt_tour: list[int],
    title: str,
) -> None:
    """在同一底图上绘制 AM 贪心路径（蓝线）与精确最优路径（红虚线）。"""
    am_ordered = coords[am_tour]
    am_closed = np.vstack([am_ordered, am_ordered[:1]])

    opt_ordered = coords[opt_tour]
    opt_closed = np.vstack([opt_ordered, opt_ordered[:1]])

    # 先画精确最优路径（红线），再叠加 AM 路径（蓝线），便于对比重合与差异
    ax.plot(
        opt_closed[:, 0],
        opt_closed[:, 1],
        "--",
        color="#dc2626",
        linewidth=2.0,
        alpha=0.88,
        zorder=3,
        label="精确最优路径",
    )
    ax.plot(
        am_closed[:, 0],
        am_closed[:, 1],
        "-o",
        color="#2563eb",
        linewidth=1.7,
        markersize=4.6,
        alpha=0.9,
        zorder=4,
        label="AM 贪心路径",
    )
    ax.scatter(
        am_closed[0, 0],
        am_closed[0, 1],
        color="#f59e0b",
        edgecolors="#111827",
        linewidths=0.6,
        marker="*",
        s=170,
        zorder=6,
        label="AM 起点",
    )
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TSP 跨规模零样本泛化评估与中文可视化")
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
    parser.add_argument("--checkpoint", type=Path, default=None, help="模型权重路径")
    parser.add_argument("--output", type=Path, default=None, help="输出图片路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--workers", type=int, default=8, help="并行求解精确最优解的进程数")
    parser.add_argument("--no_show", action="store_true", help="仅保存图片，不弹出交互窗口")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_paths = get_experiment_paths(args.save_dir, TSP.NAME, args.train_size)
    ckpt_path = args.checkpoint or exp_paths.best_checkpoint(TSP.NAME, args.train_size)
    save_path = args.output or (exp_paths.figures_dir / "tsp_generalization.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model = AttentionModel(embedding_dim=128, n_encode_layers=3, n_heads=8, problem=TSP)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.set_decode_type("greedy")

    sizes = args.eval_sizes
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.5 * len(sizes), 4.8), dpi=160)
    if len(sizes) == 1:
        axes = [axes]
    torch.manual_seed(args.seed)

    print(f"规模  | 精确最优均长 | TSP{args.train_size} 模型均长 | 平均 Gap (%)")
    print("-" * 58)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, n in enumerate(sizes):
            batch = torch.rand(args.num_samples, n, 2)
            with torch.no_grad():
                am_costs, _, am_pis = model(batch, return_pi=True)

            batch_np = batch.numpy()
            opt_results = list(pool.map(solve_tsp_exact, [batch_np[i] for i in range(args.num_samples)]))
            opt_costs = np.array([r[0] for r in opt_results], dtype=np.float64)
            am_costs_np = am_costs.numpy().astype(np.float64)
            mean_gap = float(np.mean((am_costs_np - opt_costs) / opt_costs * 100.0))

            print(
                f"TSP{n:<2d} | {opt_costs.mean():12.3f} | {am_costs_np.mean():14.3f} | {mean_gap:10.2f}%"
            )

            sample_am = float(am_costs_np[0])
            sample_opt = float(opt_costs[0])
            sample_gap = max(0.0, (sample_am - sample_opt) / sample_opt * 100.0)
            opt_tour_0 = opt_results[0][1]

            plot_am_vs_optimal(
                axes[idx],
                batch_np[0],
                am_pis[0].numpy(),
                opt_tour_0,
                f"TSP{n}\nAM={sample_am:.3f} | 最优={sample_opt:.3f} (Gap={sample_gap:.2f}%)",
            )

    fig.suptitle(
        f"TSP{args.train_size} 训练权重跨规模零样本泛化对比（AM 贪心路径 vs 精确最优路径）",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    print(f"\n跨规模泛化图已保存至: {save_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
