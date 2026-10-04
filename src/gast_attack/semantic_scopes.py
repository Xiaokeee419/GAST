"""SSC: load finalized target scopes with one branch per retained instance."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import math
import statistics
NormalizedBox = tuple[float, float, float, float]
Crop = tuple[int, int, int, int]


@dataclass(frozen=True)
class SemanticBranch:
    """A retained semantic instance; instances with identical boxes but different identities remain separate branches."""
    pair_id: int
    target_name: str
    semantic_id: str
    unit_id: str
    candidate_instance: int
    label: str
    semantic_type: str
    crop_policy: str
    original_box_norm: NormalizedBox


def _load_json(value: str | Path) -> Any:
    path = Path(value)
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def _required_text(record: Mapping[str, Any], field: str, context: str) -> str:
    value = record.get(field)
    text = str(value).strip() if value is not None else ''
    if not text:
        raise ValueError(f'{context}: missing non-empty {field}')
    return text


def _finite_number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{context}: expected a finite number, got {value!r}')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{context}: expected a finite number, got {value!r}')
    return result


def load_semantic_scopes(
    metadata_path: str | Path,
    pairs: Sequence[Mapping[str, Any]] | str | Path,
) -> dict[int, tuple[SemanticBranch, ...]]:
    """Load semantic instances by exact target filename and validate coordinates, identities, and instance indices."""
    metadata = _load_json(metadata_path)
    pair_rows = _load_json(pairs) if isinstance(pairs, (str, Path)) else pairs
    if not isinstance(metadata, dict):
        raise ValueError('semantic metadata must be a JSON object keyed by target name')
    if not isinstance(pair_rows, Sequence) or isinstance(pair_rows, (str, bytes)):
        raise ValueError('pairs must be a sequence or a JSON path')
    catalog: dict[int, tuple[SemanticBranch, ...]] = {}
    seen_targets: set[str] = set()
    for (pair_id, pair) in enumerate(pair_rows):
        context = f'pair[{pair_id}]'
        if not isinstance(pair, Mapping):
            raise ValueError(f'{context}: pair row must be an object')
        target_name = _required_text(pair, 'target', context)
        if target_name in seen_targets:
            raise ValueError(f'{context}: duplicate target name {target_name!r}')
        seen_targets.add(target_name)
        record = metadata.get(target_name)
        if not isinstance(record, Mapping):
            raise ValueError(f'{context}: no exact metadata record for {target_name!r}')
        if record.get('semantic_valid') is False:
            raise ValueError(f'{context}: metadata marks target semantic_valid=false')
        image_size = record.get('image_size')
        if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
            raise ValueError(f'{context}: image_size must be [width, height]')
        width = _finite_number(image_size[0], f'{context}.image_size[0]')
        height = _finite_number(image_size[1], f'{context}.image_size[1]')
        if width <= 0.0 or height <= 0.0:
            raise ValueError(f'{context}: image dimensions must be positive')
        picked = record.get('picked')
        if not isinstance(picked, list):
            raise ValueError(f'{context}: picked must be a list')
        active: list[SemanticBranch] = []
        identities: set[str] = set()
        instances_by_unit: dict[str, list[int]] = {}
        for (candidate_index, candidate) in enumerate(picked):
            candidate_context = f'{context}.picked[{candidate_index}]'
            if not isinstance(candidate, Mapping):
                raise ValueError(f'{candidate_context}: candidate must be an object')
            if not bool(candidate.get('kept_for_union', False)):
                continue
            unit_id = _required_text(candidate, 'semantic_unit_id', candidate_context)
            instance_raw = candidate.get('candidate_instance')
            if isinstance(instance_raw, bool) or not isinstance(instance_raw, int) or instance_raw < 0:
                raise ValueError(f'{candidate_context}: candidate_instance must be a non-negative integer')
            instance = int(instance_raw)
            semantic_id = f'{unit_id}::instance={instance}'
            if semantic_id in identities:
                raise ValueError(f'{candidate_context}: duplicate semantic_id {semantic_id!r}')
            identities.add(semantic_id)
            instances_by_unit.setdefault(unit_id, []).append(instance)
            raw_box = candidate.get('box')
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                raise ValueError(f'{candidate_context}: box must be pixel xyxy of length four')
            (x1, y1, x2, y2) = (_finite_number(value, f'{candidate_context}.box[{index}]') for (index, value) in enumerate(raw_box))
            if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
                raise ValueError(f'{candidate_context}: box {list(raw_box)!r} is not a positive in-bounds xyxy box for image_size={[width, height]}')
            label = _required_text(candidate, 'label', candidate_context)
            semantic_type = _required_text(candidate, 'semantic_type', candidate_context)
            crop_policy = _required_text(candidate, 'crop_policy', candidate_context)
            active.append(SemanticBranch(
                pair_id=int(pair_id),
                target_name=target_name,
                semantic_id=semantic_id,
                unit_id=unit_id,
                candidate_instance=instance,
                label=label,
                semantic_type=semantic_type,
                crop_policy=crop_policy,
                original_box_norm=(x1 / width, y1 / height, x2 / width, y2 / height),
            ))
        if not active:
            raise ValueError(f'{context}: no valid kept semantic boxes; refusing fallback')
        declared_kept = record.get('num_kept_boxes')
        if declared_kept is not None and int(declared_kept) != len(active):
            raise ValueError(f'{context}: num_kept_boxes={declared_kept!r} but loaded {len(active)}')
        for (unit_id, instances) in instances_by_unit.items():
            if sorted(instances) != list(range(len(instances))):
                raise ValueError(f'{context}: {unit_id!r} candidate_instance values must be contiguous from zero, got {instances!r}')
        catalog[int(pair_id)] = tuple(active)
    return catalog


def summarize_semantic_scopes(catalog: Mapping[int, Sequence[SemanticBranch]]) -> dict[str, Any]:
    """Summarize branch counts and identity consistency without changing input order or weights."""
    if not catalog:
        raise ValueError('semantic catalog is empty')
    pair_ids = sorted((int(value) for value in catalog))
    if pair_ids != list(range(len(pair_ids))):
        raise ValueError(f'catalog pair ids must be contiguous from zero, got {pair_ids!r}')
    counts: list[int] = []
    global_ids: list[str] = []
    k_per_pair: dict[int, int] = {}
    for pair_id in pair_ids:
        semantics = tuple(catalog[pair_id])
        if not semantics:
            raise ValueError(f'pair {pair_id} has no semantic boxes')
        if any((int(item.pair_id) != pair_id for item in semantics)):
            raise ValueError(f'pair {pair_id} contains a SemanticBranch owned by another pair')
        local_ids = [item.semantic_id for item in semantics]
        if len(local_ids) != len(set(local_ids)):
            raise ValueError(f'pair {pair_id} contains duplicate semantic ids')
        counts.append(len(semantics))
        k_per_pair[pair_id] = len(semantics)
        global_ids.extend(local_ids)
    distribution = {value: counts.count(value) for value in sorted(set(counts))}
    return {
        'pair_count': len(counts),
        'total_semantics': sum(counts),
        'k_min': min(counts),
        'k_max': max(counts),
        'k_mean': float(statistics.fmean(counts)),
        'k_median': float(statistics.median(counts)),
        'k_distribution': distribution,
        'k_per_pair': k_per_pair,
        'all_semantic_ids_unique': len(global_ids) == len(set(global_ids)),
    }
