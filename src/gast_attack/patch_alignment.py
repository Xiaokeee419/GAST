"""CFPA：detached FP32 cost 上的精确 Hungarian 与全 patch 损失。"""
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
    """返回保留计算图的余弦矩阵；solver 使用其 detached FP32 负值。"""
    if adversarial_patch.ndim != 2 or adversarial_patch.shape != target_patch.shape:
        raise ValueError('CFPA 要求形状一致的 [P,D] patch 特征')
    return F.normalize(adversarial_patch, dim=-1) @ F.normalize(
        target_patch, dim=-1
    ).transpose(0, 1)


def compute_full_patch_alignment_loss(
    matrix: torch.Tensor, source_indices: torch.Tensor, target_indices: torch.Tensor
) -> torch.Tensor:
    """用原 dtype、原计算图上的全部匹配 pair 求均值。"""
    return 1.0 - matrix[source_indices, target_indices].mean()


@dataclass
class PatchAssignments:
    """每层完整一对一匹配及可选的 CPU 诊断记录。"""
    source_indices: torch.Tensor
    target_indices: torch.Tensor
    source_indices_cpu: np.ndarray
    target_indices_cpu: np.ndarray
    cpu_matrices: np.ndarray
    transfer_sync_seconds: float
    cpu_hungarian_seconds: float
    index_return_seconds: float


def solve_hungarian_assignment(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最大化相似度总和，并按 target 列的稳定顺序返回完整匹配。"""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0:
        raise ValueError(f'Hungarian 要求非空方阵，实际={matrix.shape}')
    if not np.isfinite(matrix).all():
        raise FloatingPointError('Hungarian similarity matrix 含 NaN/Inf')
    patch_count = int(matrix.shape[0])
    (row_ind, col_ind) = linear_sum_assignment(-matrix)
    order = np.argsort(col_ind, kind='stable')
    rows = np.asarray(row_ind, dtype=np.int64)[order]
    cols = np.asarray(col_ind, dtype=np.int64)[order]
    expected = np.arange(patch_count, dtype=np.int64)
    if not np.array_equal(cols, expected):
        raise RuntimeError('Hungarian target columns 未形成 0..Q-1 一一覆盖')
    if np.unique(rows).size != patch_count or np.unique(cols).size != patch_count:
        raise RuntimeError('Hungarian assignment 不是严格一一对应')
    assignment_total = float(matrix[rows, cols].sum())
    diagonal_total = float(np.diagonal(matrix).sum())
    tolerance = 1e-05 * max(1, patch_count)
    if assignment_total + tolerance < diagonal_total:
        raise RuntimeError(f'Hungarian total 低于合法 diagonal：{assignment_total} < {diagonal_total}')
    return (rows, cols)


class HungarianMatcher:
    """在线程池中独立求解各层精确匹配；不复用历史 assignment。"""

    def __init__(self, workers: int) -> None:
        if workers <= 0:
            raise ValueError('workers 必须为正')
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
        """批量求解同一模型的各层矩阵；输入矩阵保留原计算图。"""
        if not matrices:
            raise ValueError('matrices 不能为空')
        shape = tuple(matrices[0].shape)
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f'Hungarian 要求方阵，实际={shape}')
        if any((tuple(matrix.shape) != shape for matrix in matrices)):
            raise RuntimeError('同模型 视觉层 similarity matrix shape 不一致')
        if any(matrix.device != matrices[0].device for matrix in matrices):
            raise RuntimeError('矩阵设备不一致')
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
        """等待并释放本匹配器的工作线程。"""
        self.executor.shutdown(wait=True, cancel_futures=False)

    def provenance(self) -> dict[str, Any]:
        """返回求解器与传输策略的描述。"""
        return {
            'solver': 'scipy.optimize.linear_sum_assignment',
            'cost': 'negative detached float32 cosine similarity',
            'parallelism': 'bounded ThreadPoolExecutor across independent layers',
            'workers': self.workers,
            'd2h': 'per-model pinned CPU buffer; queued non_blocking copies; one stream sync',
            'h2d_indices': 'one batched pinned-buffer transfer per model',
            'assignment_reuse': False,
        }
