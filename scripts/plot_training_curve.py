"""解析路由问题训练日志（支持 .log 与 metrics.csv）并绘制中文版验证集收敛曲线。"""

import argparse
import csv
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt

from utils import get_experiment_paths

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Kool et al. (ICLR 2019, Table 1) 贪心解码参考平均路径长度
PAPER_REFERENCES: dict[tuple[str, int], float] = {
    ("tsp", 20): 3.85,
    ("tsp", 50): 5.80,
    ("tsp", 100): 8.12,
    ("cvrp", 20): 6.40,
    ("cvrp", 50): 10.98,
    ("cvrp", 100): 16.80,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制 TSP / CVRP 训练收敛曲线（中文版）")
    parser.add_argument(
        "--problem",
        type=str,
        default="tsp",
        choices=["tsp", "cvrp"],
        help="问题类型（tsp 或 cvrp）",
    )
    parser.add_argument("--graph_size", type=int, default=20, help="问题规模 N")
    parser.add_argument(
        "--save_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="实验产物根目录",
    )
    parser.add_argument(
        "--log_path",
        type=Path,
        default=None,
        help="训练日志路径（支持 metrics.csv 或文本 .log；省略时自动查找默认路径）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出图片路径（省略时自动保存至对应实验的 figures/ 目录）",
    )
    parser.add_argument("--no_show", action="store_true", help="仅保存不弹窗")
    return parser.parse_args()


def _resolve_log_path(args: argparse.Namespace, exp_paths) -> Path:
    if args.log_path is not None:
        return args.log_path
    csv_path = exp_paths.metrics_file()
    legacy_log = exp_paths.logs_dir / f"train_{args.problem}{args.graph_size}.log"
    if csv_path.exists():
        return csv_path
    if legacy_log.exists():
        return legacy_log
    return csv_path


def parse_metrics(
    log_path: Path,
) -> tuple[float | None, list[int], list[float], list[int], list[float]]:
    """从 metrics.csv 或文本训练日志解析每轮验证集平均路径长度及最佳刷新点。"""
    if not log_path.exists():
        raise FileNotFoundError(f"找不到训练日志文件：{log_path}")

    init_val: float | None = None
    epochs: list[int] = []
    val_costs: list[float] = []
    best_epochs: list[int] = []
    best_costs: list[float] = []

    best_so_far = float("inf")
    if log_path.suffix.lower() == ".csv":
        with open(log_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ep = int(row["epoch"])
                val = float(row["val_cost"])
                epochs.append(ep)
                val_costs.append(val)
                if val < best_so_far:
                    best_so_far = val
                    best_epochs.append(ep)
                    best_costs.append(val)
    else:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        init_m = re.search(r"初始验证集平均路径长度:\s*([\d.]+)", text)
        init_val = float(init_m.group(1)) if init_m else None
        for m in re.finditer(r"Epoch\s+(\d+)\s*\|\s*val_cost:\s*([\d.]+)", text):
            ep = int(m.group(1))
            val = float(m.group(2))
            epochs.append(ep)
            val_costs.append(val)
            if val < best_so_far:
                best_so_far = val
                best_epochs.append(ep)
                best_costs.append(val)

    if not epochs:
        raise ValueError(f"未能从 {log_path} 解析出任何 Epoch 验证记录")
    return init_val, epochs, val_costs, best_epochs, best_costs


def main() -> None:
    args = parse_args()
    exp_paths = get_experiment_paths(args.save_dir, args.problem, args.graph_size)
    log_path = _resolve_log_path(args, exp_paths)
    output_path = args.output or (
        exp_paths.figures_dir / f"{args.problem}{args.graph_size}_training_curve.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    init_val, epochs, val_costs, best_epochs, best_costs = parse_metrics(log_path)
    title_prefix = f"{args.problem.upper()}{args.graph_size}"
    ref_val = PAPER_REFERENCES.get((args.problem, args.graph_size))

    best_idx = min(range(len(val_costs)), key=lambda i: val_costs[i])
    best_ep = epochs[best_idx]
    best_val = val_costs[best_idx]
    span_y = max(val_costs) - min(val_costs)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=160)

    # 左图：全程收敛趋势（若日志包含未训练初始值则一并标出）
    ax0 = axes[0]
    if init_val is not None:
        all_x = [-1] + epochs
        all_y = [init_val] + val_costs
        ax0.plot(all_x, all_y, color="#2563eb", linewidth=2.0, label="验证集平均路径长度（贪心）")
        ax0.scatter([-1], [init_val], color="#dc2626", s=55, zorder=5)
        ax0.annotate(
            f"未训练初始值: {init_val:.4f}",
            xy=(-1, init_val),
            xytext=(max(epochs) * 0.12, init_val - (init_val - best_val) * 0.12),
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
            fontsize=9.5,
            color="#dc2626",
            fontweight="bold",
        )
        ax0.set_xlabel("训练轮次 Epoch（-1 表示未训练初始状态）", fontsize=10)
    else:
        ax0.plot(epochs, val_costs, color="#2563eb", linewidth=2.0, label="验证集平均路径长度（贪心）")
        ax0.set_xlabel("训练轮次 Epoch", fontsize=10)

    ax0.annotate(
        f"第 {epochs[0]} 轮: {val_costs[0]:.4f}",
        xy=(epochs[0], val_costs[0]),
        xytext=(epochs[0] + max(1, len(epochs) // 6), val_costs[0] + max(span_y * 0.15, 0.05)),
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.2},
        fontsize=9.5,
        color="#1d4ed8",
    )
    if ref_val is not None:
        ax0.axhline(
            ref_val,
            color="#16a34a",
            linestyle="--",
            linewidth=1.3,
            label=f"Kool 等 (ICLR 2019) 参考值 ~{ref_val:.2f}",
        )
    ax0.set_title(f"{title_prefix} 验证集收敛曲线（全程）", fontsize=11.5, fontweight="bold")
    ax0.set_ylabel("平均路径长度", fontsize=10)
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", fontsize=9)

    # 右图：Epoch 精细收敛曲线与最佳模型刷新点
    ax1 = axes[1]
    ax1.plot(
        epochs,
        val_costs,
        color="#2563eb",
        linewidth=1.8,
        alpha=0.85,
        label="验证集平均路径长度（贪心）",
    )
    ax1.scatter(
        best_epochs,
        best_costs,
        color="#f59e0b",
        s=26,
        zorder=4,
        label=f"最佳权重刷新点（共 {len(best_epochs)} 次）",
    )
    ax1.scatter(
        [best_ep],
        [best_val],
        color="#dc2626",
        marker="*",
        s=180,
        zorder=6,
        label=f"最优值: {best_val:.4f}（第 {best_ep} 轮）",
    )
    if ref_val is not None:
        ax1.axhline(
            ref_val,
            color="#16a34a",
            linestyle="--",
            linewidth=1.3,
            label=f"Kool 等 (ICLR 2019) 参考值 ~{ref_val:.2f}",
        )
    ax1.annotate(
        f"最优均长 = {best_val:.4f}\n（第 {best_ep} 轮）",
        xy=(best_ep, best_val),
        xytext=(max(epochs[0], best_ep - max(2, len(epochs) // 3)), best_val + max(span_y * 0.2, 0.02)),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
        fontsize=9.5,
        color="#dc2626",
        fontweight="bold",
    )
    ax1.set_title(
        f"{title_prefix} 验证集收敛曲线（局部放大：Epoch {epochs[0]}–{epochs[-1]}）",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_xlabel("训练轮次 Epoch", fontsize=10)
    ax1.set_ylabel("平均路径长度", fontsize=10)
    pad = max(span_y * 0.08, 0.01)
    ax1.set_ylim(min(val_costs) - pad, val_costs[0] + pad * 1.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"训练收敛曲线图已保存至: {output_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
