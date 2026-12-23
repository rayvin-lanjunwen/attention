"""张量与嵌套批次容器的设备迁移工具。"""

from typing import Any

import torch


def move_to(var: Any, device: torch.device) -> Any:
    """递归将张量或嵌套容器（dict / list / tuple）迁移至指定计算设备。

    兼容 TSP（单一张量批次）与 CVRP（{'depot', 'loc', 'demand'} 字典批次）
    以及 BaselineDataset 产生的嵌套字典批次。
    """
    if isinstance(var, dict):
        return {k: move_to(v, device) for k, v in var.items()}
    if isinstance(var, list):
        return [move_to(v, device) for v in var]
    if isinstance(var, tuple):
        return tuple(move_to(v, device) for v in var)
    if isinstance(var, torch.Tensor):
        return var.to(device)
    return var
