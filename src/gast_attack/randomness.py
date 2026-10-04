"""Deterministic random seeds reproducible across processes."""
from __future__ import annotations

import random
import numpy as np
import torch
_MASK64 = (1 << 64) - 1


def _mix64(value: int) -> int:
    value = int(value) + 11400714819323198485 & _MASK64
    value = (value ^ value >> 30) * 13787848793156543929 & _MASK64
    value = (value ^ value >> 27) * 10723151780598845931 & _MASK64
    return (value ^ value >> 31) & _MASK64


def derive_seed(
    base_seed: int,
    pair_id: int,
    step: int,
    stream: int=0,
    semantic_ordinal: int=0,
) -> int:
    """Derive seeds from pair, step, role, and semantic identity independently of process order."""
    values = (base_seed, pair_id, step, stream, semantic_ordinal)
    if any((isinstance(value, bool) or not isinstance(value, int) for value in values)):
        raise TypeError('stable_seed inputs must be integers')
    state = 2611923443488327891
    for (ordinal, value) in enumerate(values):
        lane = int(value) & _MASK64 ^ (ordinal + 1) * 11400714819323198485
        state = _mix64(state ^ _mix64(lane))
    return state & (1 << 63) - 1


def seed_environment(seed: int, threads: int) -> None:
    """Set random seeds and thread counts while preserving the existing cuDNN backend configuration."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(int(threads))
