"""标准化实验产物目录管理。"""

from pathlib import Path
from typing import NamedTuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 项目根目录


class ExperimentPaths(NamedTuple):
    """按「问题 / 规模 / 产物类型」组织的标准实验输出路径集合。"""

    exp_dir: Path  # 单次规模实验根目录，如 outputs/tsp/tsp20
    checkpoints_dir: Path  # 模型权重保存目录
    logs_dir: Path  # 训练日志保存目录
    figures_dir: Path  # 可视化与分析图表保存目录

    def ensure_dirs(self) -> "ExperimentPaths":
        """确保 checkpoints、logs、figures 子目录均已存在。"""
        for path in (self.checkpoints_dir, self.logs_dir, self.figures_dir):
            path.mkdir(parents=True, exist_ok=True)
        return self

    def best_checkpoint(self, problem_name: str, graph_size: int) -> Path:
        """返回最佳模型权重的标准保存路径。"""
        return self.checkpoints_dir / f"best_{problem_name}{graph_size}.pt"


def get_experiment_paths(
    output_root: Union[str, Path],
    problem_name: str,
    graph_size: int,
) -> ExperimentPaths:
    """构建 <output_root>/<problem>/<problem><graph_size>/{checkpoints,logs,figures} 路径。"""
    exp_dir = Path(output_root) / problem_name / f"{problem_name}{graph_size}"
    return ExperimentPaths(
        exp_dir=exp_dir,
        checkpoints_dir=exp_dir / "checkpoints",
        logs_dir=exp_dir / "logs",
        figures_dir=exp_dir / "figures",
    )
