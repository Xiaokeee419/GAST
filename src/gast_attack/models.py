"""Image interfaces for five offline surrogate models, preserving their preprocessing and output normalization."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import os
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision import transforms as T

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def resolve_model_path(spec: Mapping[str, Any]) -> Path:
    """Resolve local weight paths; always use local_files_only for cache lookups."""
    if spec.get('path'):
        path = Path(os.path.expandvars(spec['path'])).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f'Model directory does not exist: {path}')
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        repo_id=spec['identifier'],
        revision=spec['revision'],
        local_files_only=True,
    ))


class VisualSurrogate(torch.nn.Module):
    """An image interface preserving the original preprocessing and normalization of CLIP, DINOv2, and InternVL."""
    def __init__(self, model: torch.nn.Module, spec: Mapping[str, Any]) -> None:
        super().__init__()
        self.model, self.spec = model, dict(spec)
        self.kind = spec['kind']
        self.label = spec['name']
        self.intermediate_features, self.hooks = {}, []
        size = 224 if self.kind == 'clip' else (448, 448) if self.kind == 'internvl' else (224, 224)
        steps = [T.Resize(size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                 T.Lambda(lambda image: torch.clamp(image, 0.0, 255.0) / 255.0)]
        if self.kind == 'clip':
            steps.append(T.CenterCrop(224))
        steps.append(T.Normalize(CLIP_MEAN, CLIP_STD))
        self.normalizer = T.Compose(steps)
        self.num_layers = len(self.visual_blocks())
        self.last_input_shape = None
        self.last_pixel_shape = None
        self.eval().requires_grad_(False)

    def visual_blocks(self) -> torch.nn.ModuleList:
        """Return the underlying visual encoder blocks in forward-pass order."""
        if self.kind == 'clip':
            return self.model.vision_model.encoder.layers
        if self.kind == 'dinov2':
            return self.model.encoder.layer
        if self.kind == 'internvl':
            return self.model.vision_tower.encoder.layer
        raise ValueError(f'Unknown model kind: {self.kind}')

    def remove_hooks(self) -> None:
        """Remove all currently registered intermediate feature hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def preprocess_images(self, images: torch.Tensor) -> torch.Tensor:
        """Convert [B,3,224,224] pixels on the 0-255 scale into model inputs."""
        if tuple(images.shape[-2:]) != (224, 224):
            raise ValueError('GAST attack views must be 224x224')
        if self.kind != 'internvl':
            return self.normalizer(images)
        resized = T.Resize(
            (224, 224),
            interpolation=T.InterpolationMode.BICUBIC,
            antialias=True,
        )(images)
        tiles = []
        for row in resized:
            # The square attack view produces exactly one 448 tile under the original model tiling rules.
            interpolated = F.interpolate(
                row.unsqueeze(0),
                size=(448, 448),
                mode='bilinear',
                align_corners=False,
            )[0]
            tile = torch.stack([interpolated[:, 0:448, 0:448]], dim=0)
            tiles.append(self.normalizer(tile))
        return torch.cat(tiles, dim=0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract global-branch features and trigger the currently registered intermediate hooks."""
        self.last_input_shape = list(images.shape)
        pixels = self.preprocess_images(images)
        self.last_pixel_shape = list(pixels.shape)
        if self.kind == 'clip':
            output = self.model.get_image_features(pixel_values=pixels)
        elif self.kind == 'dinov2':
            output = self.model(pixel_values=pixels).last_hidden_state[:, 0, :]
        else:
            pixels = pixels.to(next(self.model.parameters()).device, dtype=torch.bfloat16)
            output = self.model.model.get_image_features(
                pixel_values=pixels,
                vision_feature_layer=self.model.config.vision_feature_layer,
                vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
            )
        # Preserve normalization along dim=1 for InternVL [B,T,D] outputs, as in the effective implementation.
        return output / output.norm(dim=1, keepdim=True)


def load_surrogates(
    specifications: Sequence[Mapping[str, Any]], device: str | torch.device
) -> list[VisualSurrogate]:
    """Load five frozen models offline and verify the actual number of selected layers."""
    from transformers import CLIPModel, AutoModel, AutoConfig, AutoModelForImageTextToText
    from .hierarchy_alignment import get_hierarchy_layers
    models = []
    for spec in specifications:
        path = resolve_model_path(spec)
        if spec['kind'] == 'clip':
            model = CLIPModel.from_pretrained(path, local_files_only=True)
        elif spec['kind'] == 'dinov2':
            model = AutoModel.from_pretrained(path, local_files_only=True)
        elif spec['kind'] == 'internvl':
            config = AutoConfig.from_pretrained(path, local_files_only=True)
            config.text_config.base_model_tp_plan = None
            model = AutoModelForImageTextToText.from_pretrained(
                path, config=config, torch_dtype=torch.bfloat16, local_files_only=True)
        else:
            raise ValueError('The configuration contains an unknown surrogate model')
        wrapper = VisualSurrogate(model, spec).to(device)
        count = len(get_hierarchy_layers(wrapper))
        if count != int(spec['expected_layers']):
            raise RuntimeError(f'{spec["name"]} selected-layer count mismatch: {count}')
        print(f'Loaded {spec["name"]}, including {count} layers', flush=True)
        models.append(wrapper)
    if len(models) != 5:
        raise ValueError('The full configuration must include five surrogate models')
    return models


def compute_global_similarity(adversarial: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute per-sample global similarity using the fixed 2D or 3D output conventions."""
    if adversarial.shape != target.shape:
        raise ValueError('Final feature shapes do not match')
    if adversarial.ndim == 2:
        return (adversarial * target).sum(dim=1)
    if adversarial.ndim == 3:
        return (adversarial * target).sum(dim=1).mean(dim=1)
    raise ValueError('Unknown Final feature dimensionality')
