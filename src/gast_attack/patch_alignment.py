"""CFPA: exact Hungarian matching on detached FP32 costs and a loss over all patches."""
from __future__ import annotations
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def compute_patch_similarity(
    adversarial_patch: torch.Tensor, target_patch: torch.Tensor
) -> torch.Tensor:
    """Return a cosine-similarity matrix retaining its computation graph; the solver uses its detached FP32 negative."""
    if adversarial_patch.ndim != 2 or adversarial_patch.shape != target_patch.shape:
        raise ValueError('CFPA requires patch features with matching [P,D] shapes')
    return F.normalize(adversarial_patch, dim=-1) @ F.normalize(
        target_patch, dim=-1
    ).transpose(0, 1)


def compute_full_patch_alignment_loss(
    matrix: torch.Tensor, source_indices: torch.Tensor, target_indices: torch.Tensor
) -> torch.Tensor:
    """Average all matched pairs using the original dtype and computation graph."""
    return 1.0 - matrix[source_indices, target_indices].mean()


@dataclass
class PatchAssignments:
    """Complete one-to-one matching for each layer with optional CPU diagnostics."""
    source_indices: torch.Tensor
    target_indices: torch.Tensor
    source_indices_cpu: np.ndarray
    target_indices_cpu: np.ndarray
    cpu_matrices: np.ndarray
    transfer_sync_seconds: float
    cpu_hungarian_seconds: float
    index_return_seconds: float


def solve_hungarian_assignment(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximize total similarity and return complete matches in stable target-column order."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0:
        raise ValueError(f'Hungarian matching requires a nonempty square matrix; got {matrix.shape}')
    if not np.isfinite(matrix).all():
        raise FloatingPointError('Hungarian similarity matrix contains NaN/Inf')
    patch_count = int(matrix.shape[0])
    (row_ind, col_ind) = linear_sum_assignment(-matrix)
    order = np.argsort(col_ind, kind='stable')
    rows = np.asarray(row_ind, dtype=np.int64)[order]
    cols = np.asarray(col_ind, dtype=np.int64)[order]
    expected = np.arange(patch_count, dtype=np.int64)
    if not np.array_equal(cols, expected):
        raise RuntimeError('Hungarian target columns do not cover 0..Q-1 exactly once')
    if np.unique(rows).size != patch_count or np.unique(cols).size != patch_count:
        raise RuntimeError('Hungarian assignment is not strictly one-to-one')
    assignment_total = float(matrix[rows, cols].sum())
    diagonal_total = float(np.diagonal(matrix).sum())
    tolerance = 1e-05 * max(1, patch_count)
    if assignment_total + tolerance < diagonal_total:
        raise RuntimeError(f'Hungarian total is lower than the valid diagonal total: {assignment_total} < {diagonal_total}')
    return (rows, cols)


class HungarianMatcher:
    """Solve exact matching independently for each layer in a thread pool without reusing previous assignments."""

    def __init__(self, workers: int) -> None:
        if workers <= 0:
            raise ValueError('workers must be positive')
        self.workers = int(workers)
        self.executor = ThreadPoolExecutor(
            max_workers=self.workers,
            thread_name_prefix='exact_hungarian',
        )
        self._matrix_buffers: dict[tuple[int, int], torch.Tensor] = {}
        self._index_buffers: dict[tuple[int, int], torch.Tensor] = {}

    def _matrix_buffer(self, layer_count: int, patch_count: int) -> torch.Tensor:
        key = (int(layer_count), int(patch_count))
        buffer = self._matrix_buffers.get(key)
        if buffer is None:
            buffer = torch.empty(
                (layer_count, patch_count, patch_count),
                dtype=torch.float32,
                device='cpu',
                pin_memory=torch.cuda.is_available(),
            )
            self._matrix_buffers[key] = buffer
        return buffer

    def _index_buffer(self, layer_count: int, patch_count: int) -> torch.Tensor:
        key = (int(layer_count), int(patch_count))
        buffer = self._index_buffers.get(key)
        if buffer is None:
            buffer = torch.empty(
                (2, layer_count, patch_count),
                dtype=torch.int64,
                device='cpu',
                pin_memory=torch.cuda.is_available(),
            )
            self._index_buffers[key] = buffer
        return buffer

    def solve(
        self,
        matrices: list[torch.Tensor],
        *,
        keep_cpu_matrices: bool=False,
        profile_sync: bool=False,
    ) -> PatchAssignments:
        """Solve layer matrices for one model as a batch; input matrices retain their original computation graphs."""
        if not matrices:
            raise ValueError('matrices must not be empty')
        shape = tuple(matrices[0].shape)
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f'Hungarian matching requires square matrices; got {shape}')
        if any((tuple(matrix.shape) != shape for matrix in matrices)):
            raise RuntimeError('Similarity-matrix shapes differ across visual layers of the same model')
        if any(matrix.device != matrices[0].device for matrix in matrices):
            raise RuntimeError('Matrix devices do not match')
        (layer_count, patch_count) = (len(matrices), int(shape[0]))
        cpu_buffer = self._matrix_buffer(layer_count, patch_count)
        transfer_started = time.perf_counter()
        stream = torch.cuda.current_stream(matrices[0].device) if matrices[0].is_cuda else None
        for (index, matrix) in enumerate(matrices):
            cpu_buffer[index].copy_(matrix.detach().float(), non_blocking=True)
        stream.synchronize() if stream is not None else None
        transfer_seconds = time.perf_counter() - transfer_started
        cpu_array = cpu_buffer.numpy()
        hungarian_started = time.perf_counter()
        solved = list(self.executor.map(solve_hungarian_assignment, (cpu_array[i] for i in range(layer_count))))
        hungarian_seconds = time.perf_counter() - hungarian_started
        rows_np = np.stack([value[0] for value in solved], axis=0)
        cols_np = np.stack([value[1] for value in solved], axis=0)
        return_started = time.perf_counter()
        index_buffer = self._index_buffer(layer_count, patch_count)
        index_buffer[0].copy_(torch.from_numpy(rows_np))
        index_buffer[1].copy_(torch.from_numpy(cols_np))
        gpu_indices = index_buffer.to(matrices[0].device, non_blocking=True)
        if profile_sync:
            stream.synchronize() if stream is not None else None
        return_seconds = time.perf_counter() - return_started
        retained = np.array(cpu_array, copy=True) if keep_cpu_matrices else cpu_array
        return PatchAssignments(
            source_indices=gpu_indices[0],
            target_indices=gpu_indices[1],
            source_indices_cpu=rows_np,
            target_indices_cpu=cols_np,
            cpu_matrices=retained,
            transfer_sync_seconds=transfer_seconds,
            cpu_hungarian_seconds=hungarian_seconds,
            index_return_seconds=return_seconds,
        )

    def close(self) -> None:
        """Wait for and release this matcher's worker threads."""
        self.executor.shutdown(wait=True, cancel_futures=False)

    def provenance(self) -> dict[str, Any]:
        """Return a description of the solver and transfer strategy."""
        return {
            'solver': 'scipy.optimize.linear_sum_assignment',
            'cost': 'negative detached float32 cosine similarity',
            'parallelism': 'bounded ThreadPoolExecutor across independent layers',
            'workers': self.workers,
            'd2h': 'per-model pinned CPU buffer; queued non_blocking copies; one stream sync',
            'h2d_indices': 'one batched pinned-buffer transfer per model',
            'assignment_reuse': False,
        }
