"""HWSA：由模型实际视觉 blocks 推导纳入层，并逐层计算 CLS + CFPA。"""
from __future__ import annotations

from typing import Mapping, Sequence, TYPE_CHECKING
from .patch_alignment import HungarianMatcher

if TYPE_CHECKING:
    from .models import VisualSurrogate

import torch
import torch.nn.functional as F
from .patch_alignment import compute_patch_similarity, compute_full_patch_alignment_loss


def get_hierarchy_layers(model: VisualSurrogate) -> list[int]:
    """由真实 block 数确定零基层集合：去掉前四分之一和最后一层。"""
    count = len(model.visual_blocks())
    layers = list(range(int(count * 0.25), count - 1))
    if not layers:
        raise ValueError('视觉 block 数量不足')
    return layers


def register_hierarchy_hooks(model: VisualSurrogate, layers: Sequence[int]) -> None:
    """安装中间层特征 hooks，并清理上一次的 hooks 与缓存。"""
    model.remove_hooks()
    model.intermediate_features.clear()
    for layer in layers:
        def capture(_module, _inputs, output, layer=layer):
            model.intermediate_features[layer] = output[0] if isinstance(output, tuple) else output
        model.hooks.append(model.visual_blocks()[layer].register_forward_hook(capture))


def collect_hierarchy_features(
    model: VisualSurrogate, images: torch.Tensor, layers: Sequence[int], *, target: bool = False
) -> dict[int, torch.Tensor]:
    """提取层特征；target 分支使用 no-grad 后的独立副本。"""
    model.intermediate_features.clear()
    if target:
        with torch.no_grad():
            model(images)
        features = {layer: value.detach().clone() for layer, value in model.intermediate_features.items()}
    else:
        model(images)
        features = dict(model.intermediate_features)
    if sorted(features) != list(layers):
        raise RuntimeError('HWSA 实际 hooks 与纳入层不一致')
    return features


def compute_hierarchy_wide_alignment(
    adversarial: Mapping[int, torch.Tensor], target: Mapping[int, torch.Tensor],
    layers: Sequence[int], matcher: HungarianMatcher, weights: Mapping[str, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算单模型的层均值损失及逐层 CLS、CFPA 和加权损失。"""
    cls_losses, matrices = [], []
    for layer in layers:
        adv, ref = adversarial[layer][0], target[layer][0]
        cls_losses.append(1.0 - F.cosine_similarity(adv[0:1], ref[0:1], dim=-1).mean())
        matrices.append(compute_patch_similarity(adv[1:], ref[1:]))
    assignments = matcher.solve(matrices)
    patch_losses = [compute_full_patch_alignment_loss(matrix, assignments.source_indices[i], assignments.target_indices[i])
                    for i, matrix in enumerate(matrices)]
    local = float(weights['feature']) * (
        float(weights['cls']) * torch.stack(cls_losses)
        + float(weights['cfpa']) * torch.stack(patch_losses)
    )
    mean = local.mean()
    return mean, torch.stack(cls_losses), torch.stack(patch_losses), local
