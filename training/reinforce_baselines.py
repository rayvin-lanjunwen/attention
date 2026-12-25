"""REINFORCE 策略梯度训练所需的各类基线（Kool et al., ICLR 2019）。"""

import copy
from typing import Any, Optional, Union

from scipy.stats import ttest_rel
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from utils import move_to


def rollout(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 1024,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """用贪心解码批量评估模型在数据集上的路径代价。

    Note:
        该函数会将 model 切换至 eval 模式与 'greedy' 解码策略；若后续继续训练，
        调用方需重新恢复 train 模式与 'sampling' 解码策略。

    Args:
        model: 待评估的路由策略模型。
        dataset: 待评估实例数据集。
        batch_size: 推理批次大小。
        device: 推理设备；若为 None 则自动使用模型参数所在设备。

    Returns:
        位于 CPU 上的一维张量，形状为 (len(dataset),)，记录各实例的贪心路径代价。
    """
    model.eval()
    model.set_decode_type("greedy")
    if device is None:
        device = next(model.parameters()).device
    costs: list[torch.Tensor] = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            batch = move_to(batch, device)
            cost, _ = model(batch)
            costs.append(cost.cpu())
    return torch.cat(costs, dim=0)


class Baseline:
    """REINFORCE 方差缩减基线抽象接口。

    用于估计状态基线值 b(x)，构造低方差策略梯度：
        grad J = E[(L(pi) - b(x)) * grad log p_theta(pi | x)]
    """

    def wrap_dataset(self, dataset: Dataset) -> Dataset:
        """可选的数据集包装钩子，供需按 epoch 预计算基线值的子类（如 RolloutBaseline）重写。"""
        return dataset

    def unwrap_batch(self, batch: Any) -> tuple[Any, Optional[torch.Tensor]]:
        """从 DataLoader 产出的批次中拆分出 (模型输入 x, 预计算基线值 bl_val)。"""
        return batch, None

    def eval(self, x: Any, c: torch.Tensor) -> tuple[Union[torch.Tensor, float], float]:
        """在线评估当前批次的基线值与基线自身损失，返回 (bl_val, bl_loss)。"""
        raise NotImplementedError("子类必须实现eval方法")

    def epoch_callback(self, model: nn.Module, epoch: int) -> None:
        """每个 epoch 结束后的状态更新回调（如更新冻结基线模型或调整预热权重）。"""
        pass

    def state_dict(self) -> dict[str, Any]:
        """导出基线内部状态，供断点续训持久化。"""
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """从检查点恢复基线内部状态。"""
        pass


class NoBaseline(Baseline):
    """零基线（退化为无基线原始 REINFORCE，常用于消融实验或调试）。"""

    def eval(self, x: Any, c: torch.Tensor) -> tuple[float, float]:
        return 0.0, 0.0


class ExponentialBaseline(Baseline):
    """指数滑动平均（EMA）标量基线。

    按 M_t = beta * M_{t-1} + (1 - beta) * mean(c_t) 维护全局平均代价估计，
    首步直接初始化为 M_0 = mean(c_0)。
    """

    def __init__(self, beta: float = 0.8) -> None:
        assert 0.0 <= beta <= 1.0, "beta 必须在 [0, 1]"
        self.beta = beta
        self.v: Optional[torch.Tensor] = None

    def eval(self, x: Any, c: torch.Tensor) -> tuple[torch.Tensor, float]:
        """更新并返回当前 EMA 基线标量（detach 阻断梯度回传），无额外基线损失。"""
        if self.v is None:
            self.v = c.mean().detach()
        else:
            self.v = self.beta * self.v.to(c.device) + (1.0 - self.beta) * c.mean().detach()
        return self.v, 0.0

    def state_dict(self) -> dict[str, Any]:
        return {"v": self.v.detach().cpu() if self.v is not None else None}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.v = state_dict.get("v", None)


class BaselineDataset(Dataset):
    """将问题实例数据集与预计算的逐样本基线值对齐打包的 Dataset 包装器。"""

    def __init__(self, dataset: Dataset, baseline: torch.Tensor) -> None:
        super().__init__()
        assert len(dataset) == len(baseline), "数据集和基线长度必须相同"
        self.dataset = dataset
        self.baseline = baseline

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"data": self.dataset[idx], "baseline": self.baseline[idx]}


class RolloutBaseline(Baseline):
    """贪心 Rollout 基线（Kool et al., ICLR 2019, Section 3）。

    维护一个冻结的历史最优策略快照作为确定性贪心基线：
    - 每轮训练前用 wrap_dataset 预先推理整轮训练集的基线代价，避免批循环内重复前向计算；
    - 每轮训练后在独立评估集上对比候选模型与当前基线模型，仅当平均代价更低且通过单侧
      配对 t 检验（p < bl_alpha）时，深拷贝更新基线并重新采样评估集以防过拟合。
    """

    def __init__(
        self,
        model: nn.Module,
        problem: type,
        graph_size: int = 20,
        eval_size: int = 10000,
        eval_batch_size: int = 1024,
        bl_alpha: float = 0.05,
        epoch: int = 0,
    ) -> None:
        self.problem = problem
        self.graph_size = graph_size
        self.eval_size = eval_size
        self.eval_batch_size = eval_batch_size
        self.bl_alpha = bl_alpha
        self._update_model(model, epoch)

    def _update_model(self, model: nn.Module, epoch: int) -> None:
        """深拷贝最新最优模型作为基线快照，并重新采样独立评估集计算其基准分数。"""
        self.model = copy.deepcopy(model)
        # 每次基线更新后重新生成评估集，避免候选模型对固定评估集产生选择性过拟合
        self.dataset = self.problem.make_dataset(size=self.graph_size, num_samples=self.eval_size)
        self.bl_vals = rollout(self.model, self.dataset, batch_size=self.eval_batch_size)
        self.mean = self.bl_vals.mean().item()
        self.epoch = epoch

    def wrap_dataset(self, dataset: Dataset) -> Dataset:
        """在轮初用冻结基线模型预计算训练集各样本的贪心代价，封装为 BaselineDataset。"""
        bl_vals = rollout(self.model, dataset, batch_size=self.eval_batch_size)
        return BaselineDataset(dataset, bl_vals)

    def unwrap_batch(self, batch: dict[str, Any]) -> tuple[Any, torch.Tensor]:
        """从 BaselineDataset 批次字典中提取 (样本输入, 预计算基线代价)。"""
        return batch["data"], batch["baseline"]

    def eval(self, x: Any, c: torch.Tensor) -> tuple[torch.Tensor, float]:
        """在线贪心前向计算单批次基线代价（未经过 wrap_dataset 预计算时的回退路径）。"""
        with torch.no_grad():
            self.model.eval()
            self.model.set_decode_type("greedy")
            v, _ = self.model(x)
            return v, 0.0

    def epoch_callback(self, model: nn.Module, epoch: int) -> None:
        """轮末在独立评估集上执行单侧配对 t 检验，显著优于当前基线时更新快照。"""
        candidate_vals = rollout(model, self.dataset, batch_size=self.eval_batch_size)
        candidate_mean = candidate_vals.mean().item()
        if candidate_mean < self.mean:
            # ttest_rel 返回双侧 p 值；前置条件已保证均值严格更小（t < 0），故 p/2 为单侧 p 值
            t, p = ttest_rel(candidate_vals.numpy(), self.bl_vals.numpy())
            p_val = p / 2.0
            if p_val < self.bl_alpha:
                self._update_model(model, epoch)

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "epoch": self.epoch,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.model.load_state_dict(state_dict["model"])
        self.epoch = int(state_dict["epoch"])
        # 重新在当前评估集上计算恢复后的基线模型分数，保持 bl_vals / mean 与模型一致
        self.bl_vals = rollout(self.model, self.dataset, batch_size=self.eval_batch_size)
        self.mean = self.bl_vals.mean().item()


class WarmupBaseline(Baseline):
    """预热包装基线：训练前 n_epochs 轮从 ExponentialBaseline 平滑过渡到目标基线。

    训练初期策略接近随机，直接启用 RolloutBaseline 容易引入较高方差；通过按轮次线性递增
    权重 alpha = min(1.0, (epoch + 1) / n_epochs) 缓解早期不稳定问题。
    """

    def __init__(self, baseline: Baseline, n_epochs: int = 1, warmup_exp_beta: float = 0.8) -> None:
        assert n_epochs > 0, "预热周期必须大于0"
        self.baseline = baseline
        self.warmup_baseline = ExponentialBaseline(beta=warmup_exp_beta)
        self.alpha = 0.0
        self.n_epochs = n_epochs

    def wrap_dataset(self, dataset: Dataset) -> Dataset:
        """alpha > 0 时委托目标基线包装数据集，否则使用预热基线（不做 rollout 预计算）。"""
        if self.alpha > 0:
            return self.baseline.wrap_dataset(dataset)
        return self.warmup_baseline.wrap_dataset(dataset)

    def unwrap_batch(self, batch: Any) -> tuple[Any, Optional[torch.Tensor]]:
        """与 wrap_dataset 对称：alpha > 0 时由目标基线解包，否则由预热基线解包。"""
        if self.alpha > 0:
            return self.baseline.unwrap_batch(batch)
        return self.warmup_baseline.unwrap_batch(batch)

    def eval(self, x: Any, c: torch.Tensor) -> tuple[Union[torch.Tensor, float], float]:
        """按权重 alpha 在目标基线与 EMA 预热基线之间做线性插值。"""
        if self.alpha == 1.0:
            return self.baseline.eval(x, c)
        if self.alpha == 0.0:
            return self.warmup_baseline.eval(x, c)
        else:
            v, l = self.baseline.eval(x, c)
            vw, lw = self.warmup_baseline.eval(x, c)
            return (
                self.alpha * v + (1.0 - self.alpha) * vw,
                self.alpha * l + (1.0 - self.alpha) * lw,
            )

    def epoch_callback(self, model: nn.Module, epoch: int) -> None:
        """转发轮末回调至内部目标基线，并按 epoch 线性推进预热混合权重 alpha。"""
        self.baseline.epoch_callback(model, epoch)
        self.alpha = min(1.0, (epoch + 1) / float(self.n_epochs))

    def state_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "baseline": self.baseline.state_dict(),
            "warmup_baseline": self.warmup_baseline.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.alpha = float(state_dict["alpha"])
        self.baseline.load_state_dict(state_dict["baseline"])
        self.warmup_baseline.load_state_dict(state_dict["warmup_baseline"])
