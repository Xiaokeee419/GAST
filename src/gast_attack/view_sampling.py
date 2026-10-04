"""Independent SSC target/source views and shared mild target transforms."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import random
from typing import Any, Sequence, Mapping
import torch
from torch import Tensor
from torchvision.transforms import RandomResizedCrop, InterpolationMode
from torchvision.transforms import functional as TF
from .semantic_scopes import Crop, NormalizedBox, SemanticBranch
from .randomness import derive_seed


def sample_global_crop_schedule(
    pair_id: int, seed: int, steps: int, scale: Sequence[float], ratio: Sequence[float]
) -> list[dict[str, int]]:
    """An independent RRC sequence for the Final branch, invariant to sharding and execution order for a fixed pair identity."""
    schedule = []
    for step in range(steps):
        params = sample_random_crop_params(
            image_size=224, scale=tuple(scale), ratio=tuple(ratio),
            seed=derive_seed(int(seed), int(pair_id), int(step), stream=41))
        schedule.append(dict(zip(('top', 'left', 'height', 'width'), params)))
    return schedule


def _coerce_scope(scope_box):
    if scope_box is None or not isinstance(scope_box, (list, tuple)) or len(scope_box) != 4:
        return None
    try:
        return [float(v) for v in scope_box]
    except (TypeError, ValueError):
        return None


def _clamp_scope(scope_box, img_w: int, img_h: int):
    box = _coerce_scope(scope_box)
    if box is None or img_w <= 0 or img_h <= 0:
        return None
    (x1, y1, x2, y2) = box
    x1 = float(max(0.0, min(x1, float(img_w - 1))))
    x2 = float(max(0.0, min(x2, float(img_w - 1))))
    y1 = float(max(0.0, min(y1, float(img_h - 1))))
    y2 = float(max(0.0, min(y2, float(img_h - 1))))
    if x2 < x1:
        (x1, x2) = (x2, x1)
    if y2 < y1:
        (y1, y2) = (y2, y1)
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return [x1, y1, x2, y2]


def _jittered_scope_crop(
    img_w: int,
    img_h: int,
    crop_w: int,
    crop_h: int,
    scope_box,
    jitter_ratio: float=0.1,
    rng: random.Random | None = None,
) -> tuple[int, int, int, int]:
    crop_box = _clamp_scope(scope_box, img_w=img_w, img_h=img_h)
    if crop_box is None:
        raise ValueError('scope_box is invalid for semantic crop')
    (x1, y1, x2, y2) = crop_box
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    center_x = (x1 + x2) * 0.5
    center_y = (y1 + y2) * 0.5
    random_source = rng if rng is not None else random
    center_x += random_source.uniform(-jitter_ratio, jitter_ratio) * box_w
    center_y += random_source.uniform(-jitter_ratio, jitter_ratio) * box_h
    left = int(round(center_x - crop_w * 0.5))
    top = int(round(center_y - crop_h * 0.5))
    max_left = max(0, img_w - crop_w)
    max_top = max(0, img_h - crop_h)
    left = max(0, min(left, max_left))
    top = max(0, min(top, max_top))
    return (top, left, crop_h, crop_w)


def sample_scope_guided_crop(
    *,
    base_param: tuple[int, int, int, int],
    candidate: dict,
    img_w: int,
    img_h: int,
    jitter_ratio: float,
    rng: random.Random | None = None,
) -> tuple[int, int, int, int]:
    """Sample a target crop according to the scope policy, retaining the base crop size or expanding its extent."""
    (_, _, base_h, base_w) = base_param
    policy = str(candidate.get('crop_policy') or 'tight_jitter').strip().lower()
    if policy == 'global_mild':
        return (0, 0, int(img_h), int(img_w))
    if policy not in {'preserve_group', 'preserve_participants'}:
        return _jittered_scope_crop(
            img_w=img_w,
            img_h=img_h,
            crop_w=int(base_w),
            crop_h=int(base_h),
            scope_box=candidate.get('box'),
            jitter_ratio=float(jitter_ratio),
            rng=rng,
        )
    semantic_box = _clamp_scope(candidate.get('box'), img_w=img_w, img_h=img_h)
    if semantic_box is None:
        raise ValueError('candidate semantic box is invalid')
    (x1, y1, x2, y2) = semantic_box
    crop_w = min(int(img_w), max(int(base_w), int(math.ceil(x2 - x1))))
    crop_h = min(int(img_h), max(int(base_h), int(math.ceil(y2 - y1))))
    random_source = rng if rng is not None else random
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    center_x = (x1 + x2) * 0.5 + random_source.uniform(-jitter_ratio, jitter_ratio) * box_w
    center_y = (y1 + y2) * 0.5 + random_source.uniform(-jitter_ratio, jitter_ratio) * box_h
    proposed_left = int(round(center_x - crop_w * 0.5))
    proposed_top = int(round(center_y - crop_h * 0.5))
    min_left = max(0, int(math.ceil(x2 - crop_w)))
    max_left = min(int(math.floor(x1)), int(img_w - crop_w))
    min_top = max(0, int(math.ceil(y2 - crop_h)))
    max_top = min(int(math.floor(y1)), int(img_h - crop_h))
    if min_left > max_left or min_top > max_top:
        raise ValueError('semantic support box cannot fit inside computed crop')
    left = max(min_left, min(proposed_left, max_left))
    top = max(min_top, min(proposed_top, max_top))
    return (top, left, crop_h, crop_w)


@dataclass(frozen=True)
class SemanticView:
    """Independent source/target crop records for one semantic branch at a specified iteration step."""
    pair_id: int
    step: int
    semantic_id: str
    semantic_box_norm: NormalizedBox
    crop_policy: str
    target_seed: int
    source_seed: int
    target_base_rrc: Crop
    target_crop: Crop
    source_crop: Crop
    target_sampler_fallback_used: bool

    def to_dict(self) -> dict[str, Any]:
        """Return serializable view provenance records."""
        return asdict(self)


def _image_hw(image_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(image_size, bool):
        raise ValueError('image_size must be a positive integer or (height, width)')
    if isinstance(image_size, int):
        height = width = int(image_size)
    elif isinstance(image_size, (tuple, list)) and len(image_size) == 2:
        (height, width) = (int(image_size[0]), int(image_size[1]))
    else:
        raise ValueError('image_size must be a positive integer or (height, width)')
    if height <= 0 or width <= 0:
        raise ValueError('image dimensions must be positive')
    return (height, width)


def _text_seed_lane(text: str) -> int:
    state = 14695981039346656037
    for byte in text.encode('utf-8'):
        state ^= int(byte)
        state = state * 1099511628211 & (1 << 64) - 1
    return state & (1 << 63) - 1


def _semantic_role_seed(
    base_seed: int,
    pair_id: int,
    step: int,
    semantic_id: str,
    *,
    role_stream: int,
) -> int:
    if not semantic_id:
        raise ValueError('semantic_id must be non-empty')
    return derive_seed(
        int(base_seed),
        int(pair_id),
        int(step),
        stream=int(role_stream),
        semantic_ordinal=_text_seed_lane(semantic_id),
    )


def sample_random_crop_params(
    *,
    image_size: int | tuple[int, int],
    scale: tuple[float, float],
    ratio: tuple[float, float],
    seed: int,
) -> Crop:
    """Sample RRC using a local Torch RNG state while preserving the caller's RNG state."""
    (height, width) = _image_hw(image_size)
    if len(scale) != 2 or len(ratio) != 2:
        raise ValueError('scale and ratio must each contain two values')
    dummy = torch.empty((3, height, width), dtype=torch.float32)
    with torch.random.fork_rng(devices=[], enabled=True):
        torch.random.default_generator.manual_seed(int(seed))
        params = RandomResizedCrop.get_params(
            dummy,
            scale=(float(scale[0]), float(scale[1])),
            ratio=(float(ratio[0]), float(ratio[1])),
        )
    return tuple((int(value) for value in params))


def sample_semantic_views(
    semantics: Sequence[SemanticBranch],
    *,
    base_seed: int,
    pair_id: int,
    step: int,
    image_size: int | tuple[int, int]=224,
    target_scale: tuple[float, float]=(0.5, 0.9),
    source_scale: tuple[float, float]=(0.5, 1.0),
    crop_ratio: tuple[float, float]=(0.75, 4.0 / 3.0),
    target_jitter_ratio: float=0.1,
) -> tuple[SemanticView, ...]:
    """Derive independent source and target crops from semantic identity, with one-based steps."""
    values = tuple(semantics)
    if not values:
        raise ValueError('View sampling requires at least one semantic branch')
    if step <= 0:
        raise ValueError('step must be a positive 1-based integer')
    (height, width) = _image_hw(image_size)
    seen: set[str] = set()
    records: list[SemanticView] = []
    for semantic in values:
        if int(semantic.pair_id) != int(pair_id):
            raise ValueError(f'semantic {semantic.semantic_id!r} belongs to pair {semantic.pair_id}, expected {pair_id}')
        if semantic.semantic_id in seen:
            raise ValueError(f'pair {pair_id}: duplicate semantic_id {semantic.semantic_id!r}')
        seen.add(semantic.semantic_id)
        target_seed = _semantic_role_seed(
            base_seed,
            pair_id,
            step,
            semantic.semantic_id,
            role_stream=11,
        )
        source_seed = _semantic_role_seed(
            base_seed,
            pair_id,
            step,
            semantic.semantic_id,
            role_stream=29,
        )
        target_base = sample_random_crop_params(
            image_size=(height, width),
            scale=target_scale,
            ratio=crop_ratio,
            seed=target_seed,
        )
        (x1, y1, x2, y2) = semantic.original_box_norm
        candidate = {
            'box': [x1 * width, y1 * height, x2 * width, y2 * height],
            'crop_policy': semantic.crop_policy,
        }
        target_sampler_fallback_used = False
        try:
            target_crop = sample_scope_guided_crop(
                base_param=target_base,
                candidate=candidate,
                img_w=width,
                img_h=height,
                jitter_ratio=float(target_jitter_ratio),
                rng=random.Random(target_seed),
            )
        except ValueError:
            (_, _, base_h, base_w) = target_base
            target_crop = _jittered_scope_crop(
                img_w=width,
                img_h=height,
                crop_w=int(base_w),
                crop_h=int(base_h),
                scope_box=candidate['box'],
                jitter_ratio=float(target_jitter_ratio),
                rng=random.Random(target_seed),
            )
            target_sampler_fallback_used = True
        source_crop = sample_random_crop_params(
            image_size=(height, width),
            scale=source_scale,
            ratio=crop_ratio,
            seed=source_seed,
        )
        records.append(SemanticView(pair_id=int(pair_id), step=int(step), semantic_id=semantic.semantic_id, semantic_box_norm=semantic.original_box_norm, crop_policy=semantic.crop_policy, target_seed=int(target_seed), source_seed=int(source_seed), target_base_rrc=tuple((int(value) for value in target_base)), target_crop=tuple((int(value) for value in target_crop)), source_crop=tuple((int(value) for value in source_crop)), target_sampler_fallback_used=target_sampler_fallback_used))
    return tuple(records)


def resize_crop_batch(
    images: Tensor,
    crops: Sequence[tuple[int, int, int, int]],
    *,
    interpolation: InterpolationMode=InterpolationMode.BILINEAR,
) -> Tensor:
    """Apply differentiable cropping and resizing per row, with one crop box for each BCHW row."""
    if images.ndim != 4 or len(crops) != int(images.shape[0]):
        raise ValueError('row-wise crop requires one crop for each BCHW row')
    (height, width) = (int(images.shape[-2]), int(images.shape[-1]))
    views = []
    for (image, crop) in zip(images, crops):
        (top, left, crop_height, crop_width) = (int(value) for value in crop)
        if top < 0 or left < 0 or crop_height <= 0 or (crop_width <= 0) or (top + crop_height > height) or (left + crop_width > width):
            raise ValueError(f'invalid differentiable crop {crop} for {(height, width)}')
        views.append(TF.resized_crop(
            image,
            top=top,
            left=left,
            height=crop_height,
            width=crop_width,
            size=[height, width],
            interpolation=interpolation,
            antialias=True,
        ))
    return torch.stack(views, dim=0)


def _sample_rrc_local(
    rng: random.Random,
    height: int,
    width: int,
    scale: tuple[float, float],
    ratio: tuple[float, float],
) -> tuple[int, int, int, int]:
    area = float(height * width)
    (log_min, log_max) = (math.log(float(ratio[0])), math.log(float(ratio[1])))
    for _ in range(10):
        target_area = area * rng.uniform(float(scale[0]), float(scale[1]))
        aspect = math.exp(rng.uniform(log_min, log_max))
        crop_width = int(round(math.sqrt(target_area * aspect)))
        crop_height = int(round(math.sqrt(target_area / aspect)))
        if 0 < crop_width <= width and 0 < crop_height <= height:
            top = rng.randint(0, height - crop_height)
            left = rng.randint(0, width - crop_width)
            return (top, left, crop_height, crop_width)
    input_ratio = width / height
    if input_ratio < float(ratio[0]):
        crop_width = width
        crop_height = int(round(crop_width / float(ratio[0])))
    elif input_ratio > float(ratio[1]):
        crop_height = height
        crop_width = int(round(crop_height * float(ratio[1])))
    else:
        (crop_width, crop_height) = (width, height)
    return ((height - crop_height) // 2, (width - crop_width) // 2, crop_height, crop_width)


def sample_target_augmentation(
    *,
    batch_identity: int,
    step: int,
    base_seed: int,
    image_size: tuple[int, int],
    scale: tuple[float, float],
    ratio: tuple[float, float],
    flip_prob: float,
    rotation_degrees: float,
) -> dict[str, Any]:
    """Generate a shared mild augmentation plan for all semantic branches of a pair."""
    (height, width) = image_size
    rng = random.Random(derive_seed(base_seed, int(batch_identity), step, stream=1))
    return {
        'crop': _sample_rrc_local(rng, height, width, scale, ratio),
        'flip': bool(rng.random() < float(flip_prob)),
        'angle': float(rng.uniform(-float(rotation_degrees), float(rotation_degrees))),
    }


def apply_target_augmentation(views: Tensor, plan: Mapping[str, Any]) -> Tensor:
    """Apply the shared mild crop, flip, and rotation in a fixed order."""
    output = []
    (height, width) = (int(views.shape[-2]), int(views.shape[-1]))
    for view in views:
        (top, left, crop_height, crop_width) = plan['crop']
        transformed = TF.resized_crop(
            view,
            top=int(top),
            left=int(left),
            height=int(crop_height),
            width=int(crop_width),
            size=[height, width],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        if bool(plan['flip']):
            transformed = TF.hflip(transformed)
        angle = float(plan['angle'])
        if angle:
            transformed = TF.rotate(
                transformed,
                angle=angle,
                interpolation=InterpolationMode.BILINEAR,
            )
        output.append(transformed)
    return torch.stack(output, dim=0)
