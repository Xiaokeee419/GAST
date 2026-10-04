"""五个离线 surrogate 的图像接口；保留各模型实际预处理和输出归一化。"""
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
    """解析本地权重路径；缓存查找始终使用 local_files_only。"""
    if spec.get('path'):
        path = Path(os.path.expandvars(spec['path'])).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f'模型目录不存在：{path}')
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        repo_id=spec['identifier'],
        revision=spec['revision'],
        local_files_only=True,
    ))


class VisualSurrogate(torch.nn.Module):
    """保留 CLIP、DINOv2 与 InternVL 原预处理及归一化行为的图像接口。"""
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
        """返回底层视觉编码器按前向顺序排列的 blocks。"""
        if self.kind == 'clip':
            return self.model.vision_model.encoder.layers
        if self.kind == 'dinov2':
            return self.model.encoder.layer
        if self.kind == 'internvl':
            return self.model.vision_tower.encoder.layer
        raise ValueError(f'未知模型种类：{self.kind}')

    def remove_hooks(self) -> None:
        """移除当前注册的所有中间层特征 hooks。"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def preprocess_images(self, images: torch.Tensor) -> torch.Tensor:
        """将 [B,3,224,224]、0–255 像素转换为模型输入。"""
        if tuple(images.shape[-2:]) != (224, 224):
            raise ValueError('GAST 攻击视图必须是 224×224')
        if self.kind != 'internvl':
            return self.normalizer(images)
        resized = T.Resize(
            (224, 224),
            interpolation=T.InterpolationMode.BICUBIC,
            antialias=True,
        )(images)
        tiles = []
        for row in resized:
            # 方形攻击视图按原模型的 tile 规则恰好生成一个 448 tile。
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
        """提取全局分支特征，并触发当前注册的中间层 hooks。"""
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
        # InternVL 的 [B,T,D] 输出也沿 dim=1 归一化，按有效实现保留。
        return output / output.norm(dim=1, keepdim=True)


def load_surrogates(
    specifications: Sequence[Mapping[str, Any]], device: str | torch.device
) -> list[VisualSurrogate]:
    """离线加载五个冻结模型，并验证实际纳入层数。"""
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
            raise ValueError('配置中存在未知 surrogate')
        wrapper = VisualSurrogate(model, spec).to(device)
        count = len(get_hierarchy_layers(wrapper))
        if count != int(spec['expected_layers']):
            raise RuntimeError(f'{spec["name"]} 纳入层数不符：{count}')
        print(f'已加载 {spec["name"]}，纳入 {count} 层', flush=True)
        models.append(wrapper)
    if len(models) != 5:
        raise ValueError('正式配置必须包含五个 surrogate')
    return models


def compute_global_similarity(adversarial: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """按冻结的二维或三维输出约定计算逐样本全局相似度。"""
    if adversarial.shape != target.shape:
        raise ValueError('Final 特征形状不一致')
    if adversarial.ndim == 2:
        return (adversarial * target).sum(dim=1)
    if adversarial.ndim == 3:
        return (adversarial * target).sum(dim=1).mean(dim=1)
    raise ValueError('未知 Final 特征维度')
