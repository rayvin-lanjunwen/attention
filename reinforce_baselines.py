import copy
from typing import Any, Optional, Union

from scipy.stats import ttest_rel
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def rollout(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 1024,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """批量贪心测分器"""
    model.eval()
    model.set_decode_type("greedy")
    if device is None:
        device = next(model.parameters()).device
    costs: list[torch.Tensor] = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            cost, _ = model(batch)
            costs.append(cost.cpu())
    return torch.cat(costs, dim=0)


class Baseline:
    """基线接口"""

    def wrap_dataset(self, dataset: Dataset) -> Dataset:
        """包装数据集"""
        return dataset

    def unwrap_batch(self, batch: Any) -> tuple[Any, Optional[torch.Tensor]]:
        """解包批次数据"""
        return batch, None

    def eval(self, x: torch.Tensor, c: torch.Tensor) -> tuple[Union[torch.Tensor, float], float]:
        """评估基线"""
        raise NotImplementedError("子类必须实现eval方法")

    def epoch_callback(self, model: nn.Module, epoch: int) -> None:
        """每个epoch结束时的回调"""
        pass


class NoBaseline(Baseline):
    """无基线"""

    def eval(self, x: torch.Tensor, c: torch.Tensor) -> tuple[float, float]:
        return 0.0, 0.0


class ExponentialBaseline(Baseline):
    """指数滑动平均基线"""

    def __init__(self, beta: float = 0.8) -> None:
        assert 0.0 <= beta <= 1.0, "beta 必须在 [0, 1]"
        self.beta = beta
        self.v: Optional[torch.Tensor] = None

    def eval(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, float]:
        if self.v is None:
            self.v = c.mean().detach()
        else:
            self.v = self.beta * self.v + (1.0 - self.beta) * c.mean().detach()
        return self.v, 0.0


class BaselineDataset(Dataset):
    """基线数据集包装器"""

    def __init__(self, dataset: Dataset, baseline: torch.Tensor) -> None:
        super().__init__()
        assert len(dataset) == len(baseline), "数据集和基线长度必须相同"
        self.dataset = dataset
        self.baseline = baseline

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"data": self.dataset[idx], "baseline": self.baseline[idx]}


class RolloutBaseline(Baseline):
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
        """更新基线模型"""
        self.model = copy.deepcopy(model)
        self.dataset = self.problem.make_dataset(size=self.graph_size, num_samples=self.eval_size)
        self.bl_vals = rollout(self.model, self.dataset, batch_size=self.eval_batch_size)
        self.mean = self.bl_vals.mean().item()
        self.epoch = epoch

    def wrap_dataset(self, dataset: Dataset) -> Dataset:
        """包装数据集"""
        bl_vals = rollout(self.model, dataset, batch_size=self.eval_batch_size)
        return BaselineDataset(dataset, bl_vals)

    def unwrap_batch(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """解包批次数据"""
        return batch["data"], batch["baseline"]

    def eval(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, float]:
        """评估基线"""
        with torch.no_grad():
            self.model.eval()
            self.model.set_decode_type("greedy")
            v, _ = self.model(x)
            return v, 0.0

    def epoch_callback(self, model: nn.Module, epoch: int) -> None:
        """轮末评估与 t 检验回调"""
        candidate_vals = rollout(model, self.dataset, batch_size=self.eval_batch_size)
        candidate_mean = candidate_vals.mean().item()
        if candidate_mean < self.mean:
            t, p = ttest_rel(candidate_vals.numpy(), self.bl_vals.numpy())
            p_val = p / 2.0
            if p_val < self.bl_alpha:
                self._update_model(model, epoch)


class WarmupBaseline(Baseline):
    """预热基线"""

    def __init__(self, baseline: Baseline, n_epochs: int = 1, warmup_exp_beta: float = 0.8) -> None:
        assert n_epochs > 0, "预热周期必须大于0"
        self.baseline = baseline
        self.warmup_baseline = ExponentialBaseline(beta=warmup_exp_beta)
        self.alpha = 0.0
        self.n_epochs = n_epochs

    def wrap_dataset(self, dataset: Dataset) -> Dataset:
        """包装数据集"""
        if self.alpha > 0:
            return self.baseline.wrap_dataset(dataset)
        return self.warmup_baseline.wrap_dataset(dataset)

    def unwrap_batch(self, batch: Any) -> tuple[Any, Optional[torch.Tensor]]:
        """解包批次数据"""
        if self.alpha > 0:
            return self.baseline.unwrap_batch(batch)
        return self.warmup_baseline.unwrap_batch(batch)

    def eval(self, x: torch.Tensor, c: torch.Tensor) -> tuple[Union[torch.Tensor, float], float]:
        """评估基线"""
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
        """轮末评估与 t 检验回调"""
        self.baseline.epoch_callback(model, epoch)
        self.alpha = min(1.0, (epoch + 1) / float(self.n_epochs))
