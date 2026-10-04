"""Per-semantic mean-absolute normalization, independent momentum, and equal-weight aggregation."""
from __future__ import annotations

from typing import Mapping, Sequence

import torch


def normalize_semantic_gradient(
    gradient: torch.Tensor, epsilon: float = 1e-12
) -> torch.Tensor:
    """Normalize each semantic branch gradient by its mean absolute value over C/H/W."""
    if gradient.ndim != 4 or not torch.isfinite(gradient).all():
        raise ValueError('Semantic gradients must be finite and have shape [K,C,H,W]')
    return gradient / (gradient.abs().mean(dim=(1, 2, 3), keepdim=True) + epsilon)


def update_semantic_momentum(
    previous_state: torch.Tensor | None, normalized_gradient: torch.Tensor, momentum: float = 0.9
) -> torch.Tensor:
    """Update momentum for one semantic branch; initialize the state directly from the normalized gradient."""
    if previous_state is None:
        return normalized_gradient.detach()
    return (float(momentum) * previous_state + normalized_gradient).detach()


def aggregate_semantic_gradients(
    normalized: torch.Tensor, owners: Sequence[tuple[int, str]],
    state: Mapping[tuple[int, str], torch.Tensor], momentum: float = 0.9,
) -> tuple[torch.Tensor, dict[tuple[int, str], torch.Tensor]]:
    """Update branch momentum independently and average with equal weights; return the aggregated gradient and new states."""
    if len(owners) != len(normalized) or len(set(owners)) != len(owners):
        raise ValueError('Semantic owners do not match gradient rows or contain duplicates')
    updated = {key: value.detach().clone() for key, value in state.items()}
    for row, owner in enumerate(owners):
        updated[owner] = update_semantic_momentum(updated.get(owner), normalized[row], momentum)
    fused = torch.stack([updated[key] for key in owners], dim=0).mean(dim=0).unsqueeze(0).float()
    if not torch.isfinite(fused).all():
        raise FloatingPointError('Aggregated momentum is non-finite')
    return fused, updated
