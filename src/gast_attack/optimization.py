"""逐语义 mean-absolute 归一化、独立 momentum 和等权融合。"""
from __future__ import annotations

from typing import Mapping, Sequence

import torch


def normalize_semantic_gradient(
    gradient: torch.Tensor, epsilon: float = 1e-12
) -> torch.Tensor:
    """按每个语义分支的 C/H/W 绝对均值归一化梯度。"""
    if gradient.ndim != 4 or not torch.isfinite(gradient).all():
        raise ValueError('语义梯度必须是有限的 [K,C,H,W]')
    return gradient / (gradient.abs().mean(dim=(1, 2, 3), keepdim=True) + epsilon)


def update_semantic_momentum(
    previous_state: torch.Tensor | None, normalized_gradient: torch.Tensor, momentum: float = 0.9
) -> torch.Tensor:
    """更新一个语义分支的动量；首次状态直接使用归一化梯度。"""
    if previous_state is None:
        return normalized_gradient.detach()
    return (float(momentum) * previous_state + normalized_gradient).detach()


def aggregate_semantic_gradients(
    normalized: torch.Tensor, owners: Sequence[tuple[int, str]],
    state: Mapping[tuple[int, str], torch.Tensor], momentum: float = 0.9,
) -> tuple[torch.Tensor, dict[tuple[int, str], torch.Tensor]]:
    """分别更新分支动量并等权平均；返回融合梯度及新状态。"""
    if len(owners) != len(normalized) or len(set(owners)) != len(owners):
        raise ValueError('语义 owner 与梯度行不一致或重复')
    updated = {key: value.detach().clone() for key, value in state.items()}
    for row, owner in enumerate(owners):
        updated[owner] = update_semantic_momentum(updated.get(owner), normalized[row], momentum)
    fused = torch.stack([updated[key] for key in owners], dim=0).mean(dim=0).unsqueeze(0).float()
    if not torch.isfinite(fused).all():
        raise FloatingPointError('融合 momentum 非有限')
    return fused, updated
