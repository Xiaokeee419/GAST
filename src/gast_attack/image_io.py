"""Input transforms and PNG export that preserve the pixel scale."""
from __future__ import annotations

from typing import Any, Mapping
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T
from torchvision.utils import save_image


def image_to_pixel_tensor(image: Image.Image) -> torch.Tensor:
    """Convert to a CHW floating-point tensor while preserving the 0-255 pixel scale."""
    array = np.array(image, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).view(image.height, image.width, len(image.getbands())).permute(2, 0, 1).contiguous().to(dtype=torch.get_default_dtype())


def load_pair_images(
    data_root: str | Path, config: dict[str, Any], pair: Mapping[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read the source, the global target, and the directly resized semantic target."""
    root, data = Path(data_root), config['data']
    transform = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                           T.Lambda(lambda img: img.convert('RGB')), T.Lambda(image_to_pixel_tensor)])
    with Image.open(root / data['source_dir'] / pair['source']) as image:
        source = transform(image).unsqueeze(0)
    with Image.open(root / data['target_dir'] / pair['target']) as image:
        global_target = transform(image).unsqueeze(0)
        direct = image.convert('RGB')
        if direct.size != (224, 224):
            direct = direct.resize((224, 224), Image.Resampling.BICUBIC)
        semantic_target = image_to_pixel_tensor(direct).unsqueeze(0)
    return source, global_target, semantic_target


def save_adversarial_image(
    path: str | Path, source: torch.Tensor, delta: torch.Tensor, epsilon: float
) -> int:
    """Save using the fixed PNG rules and reload the image to verify its actual pixel L-infinity perturbation."""
    path = Path(path)
    pixels = torch.clamp((source.detach().cpu() + delta.detach().cpu()) / 255.0, 0.0, 1.0)
    temporary = path.with_name(f'.{path.stem}.tmp-{os.getpid()}.png')
    save_image(pixels, temporary)
    with Image.open(temporary) as image:
        saved = np.asarray(image.convert('RGB'), dtype=np.int16)
    clean = source.detach().cpu()[0].permute(1, 2, 0).numpy().astype(np.int16)
    linf = int(np.abs(saved - clean).max())
    if linf > epsilon:
        raise RuntimeError('The saved image exceeds the L-infinity perturbation bound')
    temporary.replace(path)
    return linf
