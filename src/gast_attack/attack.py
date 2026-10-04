"""Per-pair GAST attack: SSC -> HWSA/CFPA -> per-semantic momentum, plus one Final branch."""
from __future__ import annotations

from typing import Any, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from .models import VisualSurrogate
    from .semantic_scopes import SemanticBranch
    from .view_sampling import SemanticView

from dataclasses import dataclass
import math
import time
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .patch_alignment import HungarianMatcher
from .hierarchy_alignment import (
    get_hierarchy_layers,
    register_hierarchy_hooks,
    collect_hierarchy_features,
    compute_hierarchy_wide_alignment,
)
from .optimization import normalize_semantic_gradient, aggregate_semantic_gradients
from .models import compute_global_similarity
from .view_sampling import (
    sample_semantic_views,
    resize_crop_batch,
    sample_target_augmentation,
    apply_target_augmentation,
)


@dataclass
class AttackStepResult:
    delta_after: torch.Tensor
    final_gradient: torch.Tensor
    semantic_gradient: torch.Tensor
    total_gradient: torch.Tensor
    raw_semantic_gradients: torch.Tensor
    global_crop: torch.Tensor
    semantic_target_views: torch.Tensor
    crop_records: list
    target_mild_plan: dict
    metrics: dict
    layer_losses: list


def projected_sign_step(
    delta: torch.Tensor, total_gradient: torch.Tensor, alpha: float, epsilon: float
) -> torch.Tensor:
    """Take a signed gradient-descent step on the 0-255 scale and project onto the L-infinity perturbation constraint."""
    return torch.clamp(delta.detach() - alpha * total_gradient.detach().sign(), -epsilon, epsilon)


class GASTAttack:
    """Maintain five-model features, independent semantic momentum, and per-step perturbation updates for an image pair."""
    def __init__(
        self, *, models: Sequence[VisualSurrogate], pair_id: int,
        source: torch.Tensor, global_target: torch.Tensor, semantic_target: torch.Tensor,
        semantics: Sequence[SemanticBranch], crop_schedule: Sequence[dict[str, int]],
        config: dict[str, Any], device: str | torch.device, expected_model_count: int = 5,
    ) -> None:
        self.models = models
        self.model_count = len(models)
        self.pair_id = int(pair_id)
        self.config = config
        self.device = torch.device(device)
        if self.model_count != int(expected_model_count) or self.model_count <= 0:
            raise ValueError(
                f'GAST surrogate count mismatch: expected={expected_model_count}, '
                f'observed={self.model_count}')
        if source.shape != (1, 3, 224, 224):
            raise ValueError('GAST requires a single RGB 224x224 source image')
        if global_target.shape != source.shape or semantic_target.shape != source.shape or not semantics:
            raise ValueError('Invalid target shape or semantic branches')
        self.source, self.global_target, self.semantic_target = (
            value.to(device) for value in (source, global_target, semantic_target))
        self.semantics = tuple(semantics)
        self.crop_schedule = crop_schedule
        self.selections = {i: get_hierarchy_layers(model) for i, model in enumerate(models)}
        self.layer_count = sum(map(len, self.selections.values()))
        self.matcher = HungarianMatcher(int(config['runtime']['hungarian_workers']))
        self.momentum_state = {}
        self.final_target_features = None
        for model in models:
            model.eval().requires_grad_(False)

    @staticmethod
    def _clear_model_features(model: VisualSurrogate) -> None:
        model.remove_hooks()
        model.intermediate_features.clear()

    def compute_global_final_gradient(
        self, delta: torch.Tensor, step: int
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Compute the global branch once and accumulate gradients back to the perturbation in the original model order."""
        if self.final_target_features is None:
            self.final_target_features = {}
            with torch.no_grad():
                for i, model in enumerate(self.models):
                    self._clear_model_features(model)
                    self.final_target_features[i] = model(self.global_target).detach().clone()
        params = self.crop_schedule[step]
        crop = TF.resized_crop(self.source + delta, params['top'], params['left'],
                               params['height'], params['width'], [224, 224],
                               InterpolationMode.BILINEAR, antialias=True)
        crop_gradient = torch.zeros_like(crop, dtype=torch.float32)
        losses = []
        for i, model in enumerate(self.models):
            self._clear_model_features(model)
            loss = -compute_global_similarity(model(crop), self.final_target_features[i])[0]
            losses.append(float(loss.detach().float().cpu()))
            gradient = torch.autograd.grad(loss / self.model_count, crop)[0]
            crop_gradient.add_(gradient.detach().float())
        gradient = torch.autograd.grad(
            crop,
            delta,
            grad_outputs=crop_gradient.to(crop.dtype),
        )[0].float()
        return gradient, crop, losses

    def sample_semantic_target_views(
        self, step: int
    ) -> tuple[tuple[SemanticView, ...], torch.Tensor, dict[str, Any]]:
        """Sample per-semantic views and apply a shared augmentation plan to all target branches."""
        view = self.config['views']
        records = sample_semantic_views(
            self.semantics, base_seed=int(self.config['semantic_seed']), pair_id=self.pair_id,
            step=int(step) + 1, image_size=224, target_scale=tuple(view['target_scale']),
            source_scale=tuple(view['source_scale']), crop_ratio=tuple(view['ratio']),
            target_jitter_ratio=float(view['target_jitter']))
        base = resize_crop_batch(self.semantic_target.expand(len(records), -1, -1, -1),
                                 [r.target_crop for r in records], interpolation=InterpolationMode.BICUBIC).detach()
        mild = sample_target_augmentation(
            batch_identity=self.pair_id, step=int(step) + 1, base_seed=int(self.config['semantic_seed']),
            image_size=(224, 224), scale=tuple(view['mild_scale']), ratio=tuple(view['mild_ratio']),
            flip_prob=float(view['mild_flip_probability']), rotation_degrees=float(view['mild_rotation_degrees']))
        return records, apply_target_augmentation(base, mild).detach(), mild

    def step(
        self, delta: torch.Tensor, step: int, *, capture_details: bool = False
    ) -> AttackStepResult:
        """Run a zero-based iteration step and return the perturbation, gradients, crop records, and diagnostics."""
        if not 0 <= int(step) < int(self.config['attack']['steps']):
            raise ValueError('Step out of range')
        started = time.perf_counter()
        leaf = delta.detach().clone().to(self.device).requires_grad_(True)
        final_gradient, global_crop, final_losses = self.compute_global_final_gradient(leaf, step)
        records, target_views, mild = self.sample_semantic_target_views(step)
        raw = [torch.zeros_like(leaf, dtype=torch.float32) for _ in records]
        losses = [0.0 for _ in records]
        details = []
        for model_index, model in enumerate(self.models):
            layers = self.selections[model_index]
            register_hierarchy_hooks(model, layers)
            for s, record in enumerate(records):
                target = collect_hierarchy_features(model, target_views[s:s+1], layers, target=True)
                source_view = resize_crop_batch(
                    self.source + leaf,
                    [record.source_crop],
                    interpolation=InterpolationMode.BILINEAR,
                )
                adversarial = collect_hierarchy_features(model, source_view, layers)
                model_loss, cls, patch, local = compute_hierarchy_wide_alignment(
                    adversarial, target, layers, self.matcher, self.config['loss'])
                contribution = model_loss / self.model_count
                values = torch.cat((
                    model_loss.reshape(1),
                    contribution.reshape(1),
                    cls,
                    patch,
                    local,
                )).detach().float().cpu()
                if not torch.isfinite(values).all():
                    raise FloatingPointError('Non-finite HWSA/CFPA loss')
                losses[s] += float(values[1])
                gradient = torch.autograd.grad(contribution, leaf)[0].float()
                raw[s].add_(gradient.detach())
                if capture_details:
                    details.append({'semantic_index': s, 'model_index': model_index,
                                    'layers': layers, 'values': values.tolist()})
                model.intermediate_features.clear()
            self._clear_model_features(model)
        raw_stack = torch.cat(raw, dim=0).float()
        normalized = normalize_semantic_gradient(
            raw_stack,
            float(self.config['optimization']['normalization_epsilon']),
        )
        owners = [(self.pair_id, r.semantic_id) for r in records]
        semantic_gradient, self.momentum_state = aggregate_semantic_gradients(
            normalized, owners, self.momentum_state, float(self.config['optimization']['momentum']))
        total = final_gradient + semantic_gradient
        norms = [float(value.norm().detach().cpu()) for value in (final_gradient, semantic_gradient, total)]
        raw_norms = [float(row.norm().cpu()) for row in raw_stack]
        if any(not math.isfinite(v) or v <= 0 for v in norms + raw_norms):
            raise FloatingPointError('Encountered non-finite or zero gradients')
        attack = self.config['attack']
        updated = projected_sign_step(
            leaf,
            total,
            float(attack['alpha_255']),
            float(attack['epsilon_255']),
        )
        linf = float(updated.abs().max().cpu())
        if linf > float(attack['epsilon_255']) + 1e-6:
            raise RuntimeError('L-infinity projection exceeded the perturbation bound')
        metrics = {
            'pair_id': self.pair_id, 'step': int(step), 'view_resolution': 224,
            'semantic_count': len(records), 'layers_per_model': {m.label: len(self.selections[i]) for i, m in enumerate(self.models)},
            'assignment_count': len(records) * self.layer_count,
            'final_loss': float(np.mean(final_losses)), 'final_model_losses': final_losses,
            'semantic_losses': losses, 'raw_semantic_gradient_l2': raw_norms,
            'normalized_gradient_abs_mean': [float(row.abs().mean().cpu()) for row in normalized],
            'momentum_l2': [float(self.momentum_state[key].norm().cpu()) for key in owners],
            'final_gradient_l2': norms[0], 'semantic_gradient_l2': norms[1], 'total_gradient_l2': norms[2],
            'delta_linf_255': linf, 'wall_seconds': time.perf_counter() - started,
            'model_input_shapes': {m.label: {'attack_view': m.last_input_shape, 'pixels': m.last_pixel_shape} for m in self.models},
        }
        return AttackStepResult(updated, final_gradient.detach(), semantic_gradient.detach(), total.detach(),
                          raw_stack, global_crop.detach(), target_views, [r.to_dict() for r in records],
                          mild, metrics, details)

    def close(self) -> None:
        """Release matching threads and model hooks, and clear momentum and caches for the current pair."""
        self.matcher.close()
        for model in self.models:
            self._clear_model_features(model)
        self.final_target_features = None
        self.momentum_state.clear()
