"""解析 TSP 训练日志并绘制中文版验证集平均路径长度收敛曲线。"""

import argparse
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制 TSP 训练收敛曲线（中文版）")
    parser.add_argument(
        "--log_path",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "tsp" / "tsp20" / "logs" / "train_tsp20.log",
        help="训练日志路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "tsp" / "tsp20" / "figures" / "tsp20_training_curve.png",
        help="输出图片路径",
    )
    parser.add_argument("--no_show", action="store_true", help="仅保存不弹窗")
    return parser.parse_args()


def parse_log(log_path: Path) -> tuple[float | None, list[int], list[float], list[int], list[float]]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    init_m = re.search(r"初始验证集平均路径长度:\s*([\d.]+)", text)
    init_val = float(init_m.group(1)) if init_m else None

    epochs: list[int] = []
    val_costs: list[float] = []
    best_epochs: list[int] = []
    best_costs: list[float] = []

    best_so_far = float("inf")
    for m in re.finditer(r"Epoch\s+(\d+)\s*\|\s*val_cost:([\d.]+)", text):
        ep = int(m.group(1))
        val = float(m.group(2))
        epochs.append(ep)
        val_costs.append(val)
        if val < best_so_far:
            best_so_far = val
            best_epochs.append(ep)
            best_costs.append(val)

    return init_val, epochs, val_costs, best_epochs, best_costs


def main() -> None:
    args = parse_args()
    init_val, epochs, val_costs, best_epochs, best_costs = parse_log(args.log_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    best_idx = min(range(len(val_costs)), key=lambda i: val_costs[i])
    best_ep = epochs[best_idx]
    best_val = val_costs[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=160)

    # 左图：全程收敛趋势（含未训练初始值）
    ax0 = axes[0]
    if init_val is not None:
        all_x = [-1] + epochs
        all_y = [init_val] + val_costs
        ax0.plot(all_x, all_y, color="#2563eb", linewidth=2.0, label="验证集平均路径长度（贪心）")
        ax0.scatter([-1], [init_val], color="#dc2626", s=55, zorder=5)
        ax0.annotate(
            f"未训练初始值: {init_val:.4f}",
            xy=(-1, init_val),
            xytext=(12, init_val - 0.35),
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
            fontsize=9.5,
            color="#dc2626",
            fontweight="bold",
        )
    else:
        ax0.plot(epochs, val_costs, color="#2563eb", linewidth=2.0, label="验证集平均路径长度（贪心）")

    ax0.annotate(
        f"第 0 轮: {val_costs[0]:.4f}",
        xy=(0, val_costs[0]),
        xytext=(16, val_costs[0] + 0.65),
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.2},
        fontsize=9.5,
        color="#1d4ed8",
    )
    ax0.axhline(3.85, color="#16a34a", linestyle="--", linewidth=1.3, label="Kool 等 (ICLR 2019) 参考值 ~3.85")
    ax0.set_title("TSP20 验证集收敛曲线（全程）", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("训练轮次 Epoch（-1 表示未训练初始状态）", fontsize=10)
    ax0.set_ylabel("平均路径长度（10,000 张验证图）", fontsize=10)
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", fontsize=9)

    # 右图：Epoch 0~99 精细收敛曲线与最佳模型刷新点
    ax1 = axes[1]
    ax1.plot(epochs, val_costs, color="#2563eb", linewidth=1.8, alpha=0.85, label="验证集平均路径长度（贪心）")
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
    ax1.axhline(3.85, color="#16a34a", linestyle="--", linewidth=1.3, label="Kool 等 (ICLR 2019) 参考值 ~3.85")
    ax1.annotate(
        f"最优均长 = {best_val:.4f}\n（第 {best_ep} 轮）",
        xy=(best_ep, best_val),
        xytext=(best_ep - 34, best_val + 0.045),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
        fontsize=9.5,
        color="#dc2626",
        fontweight="bold",
    )
    ax1.set_title("TSP20 验证集收敛曲线（局部放大：Epoch 0–99）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("训练轮次 Epoch", fontsize=10)
    ax1.set_ylabel("平均路径长度", fontsize=10)
    ax1.set_ylim(min(val_costs) - 0.01, val_costs[0] + 0.015)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"训练收敛曲线图已保存至: {args.output}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
