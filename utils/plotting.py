"""路由问题路径可视化共享绘图工具。"""

from typing import Optional

from matplotlib.axes import Axes
import torch


def plot_tour(
    ax: Axes,
    coords: torch.Tensor,
    tour: torch.Tensor,
    title: str,
    *,
    linewidth: float = 2.0,
    markersize: float = 6.0,
    start_size: float = 180.0,
    title_fontsize: float = 12.0,
    legend_fontsize: Optional[float] = None,
) -> None:
    """在指定子图 ax 上绘制单张单位正方形 [0, 1]^2 内的闭合 TSP 路径。

    Args:
        ax: 目标 Matplotlib 子图对象。
        coords: 城市二维坐标，形状为 (N, 2)。
        tour: 城市访问顺序索引，形状为 (N,)。
        title: 子图标题文本。
        linewidth: 路径连线线宽。
        markersize: 城市节点圆点大小。
        start_size: 起点五角星标记面积大小。
        title_fontsize: 子图标题字号。
        legend_fontsize: 图例字号；为 None 时沿用 Matplotlib 默认字号。
    """
    ordered = coords[tour]  # (N, 2) 按访问顺序重排坐标
    closed = torch.cat([ordered, ordered[:1]], dim=0)  # (N+1, 2) 末尾补回起点闭合

    ax.plot(
        closed[:, 0],
        closed[:, 1],
        "-o",
        color="#2563eb",
        linewidth=linewidth,
        markersize=markersize,
    )
    ax.scatter(
        closed[0, 0],
        closed[0, 1],
        color="#dc2626",
        marker="*",
        s=start_size,
        zorder=5,
        label="Start",
    )
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    if legend_fontsize is None:
        ax.legend(loc="upper right")
    else:
        ax.legend(loc="upper right", fontsize=legend_fontsize)
