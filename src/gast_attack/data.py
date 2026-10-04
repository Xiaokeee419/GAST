"""Pair identities, semantic inputs, and image integrity."""
from __future__ import annotations
from pathlib import Path
from dataclasses import replace
import hashlib
from typing import Any, Sequence
from PIL import Image
from .serialization import read_json
from .semantic_scopes import SemanticBranch, load_semantic_scopes, summarize_semantic_scopes


def validate_image_filename(value: str) -> str:
    """Check that each image name in the manifest is a single filename."""
    if not isinstance(value, str) or not value or Path(value).name != value or '/' in value or '\\' in value:
        raise ValueError(f'Input must be a single filename: {value!r}')
    return value


def file_sha256(path: str | Path) -> str:
    """Compute file checksums incrementally to verify images against the input manifest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_rng_pair_id(pair: dict[str, Any]) -> int:
    """Retrieve the identity in the original pair order, preserving the random stream from before reindexing."""
    value = pair.get("pair_index", pair["index"])
    if type(value) is not int or value < 0:
        raise ValueError("pair_index must be a nonnegative integer")
    return value


def bind_semantics_to_rng(
    semantics: Sequence[SemanticBranch], sample_id: int, rng_pair_id: int
) -> tuple[SemanticBranch, ...]:
    """Copy branches and bind their original random-stream identity while preserving the sample identity from the input manifest."""
    if not semantics or any(branch.pair_id != sample_id for branch in semantics):
        raise ValueError("Semantic branches do not match sample_id")
    return tuple(replace(branch, pair_id=rng_pair_id) for branch in semantics)


def load_dataset(
    data_root: str | Path, config: dict[str, Any], *, validate_images: bool = True
) -> tuple[list[dict[str, Any]], dict[int, tuple[SemanticBranch, ...]], dict[str, Any]]:
    """Validate pairs and semantic inputs, optionally checking image dimensions and checksums supplied in the manifest."""
    root = Path(data_root)
    data = config['data']
    pairs = read_json(root / data['pairs'])
    if not isinstance(pairs, list) or len(pairs) != int(data['expected_pairs']):
        raise ValueError('Pair count does not match the configuration')
    sources, targets, rng_ids = set(), set(), set()
    for i, pair in enumerate(pairs):
        if not isinstance(pair, dict) or type(pair.get('index')) is not int or pair['index'] != i:
            raise ValueError(f'Pair index does not match the manifest row order: {i}')
        if not {'index', 'source', 'target'} <= set(pair) or set(pair) - {
            'index', 'pair_index', 'source', 'target', 'source_sha256', 'target_sha256'
        }:
            raise ValueError(f'Pair fields do not match: {i}')
        rng_pair_id = get_rng_pair_id(pair)
        if rng_pair_id in rng_ids:
            raise ValueError('Duplicate pair_index')
        rng_ids.add(rng_pair_id)
        source, target = validate_image_filename(pair['source']), validate_image_filename(pair['target'])
        if source in sources or target in targets:
            raise ValueError('Duplicate pair source/target')
        sources.add(source)
        targets.add(target)
    scopes = load_semantic_scopes(root / data['semantic_scopes'], pairs)
    metadata = read_json(root / data['semantic_scopes'])
    if set(metadata) != targets:
        raise ValueError('Scopes do not match the set of target filenames')
    for dirname, expected in ((data['source_dir'], sources), (data['target_dir'], targets)):
        directory = root / dirname
        actual = {p.name for p in directory.iterdir() if p.is_file()}
        if actual != expected:
            raise ValueError(f'{dirname} file set does not match the manifest')
    if validate_images:
        for i, pair in enumerate(pairs):
            for role in ('source', 'target'):
                expected_hash = pair.get(f'{role}_sha256')
                image_path = root / data[f'{role}_dir'] / pair[role]
                if expected_hash is not None and file_sha256(image_path) != expected_hash:
                    raise ValueError(f'{role} image checksum does not match the manifest: pair {i}')
            with Image.open(root / data['source_dir'] / pair['source']) as image:
                image.load()
                if image.size != (224, 224):
                    raise ValueError(f'Source must be 224x224: pair {i}')
            with Image.open(root / data['target_dir'] / pair['target']) as image:
                image.load()
                if list(image.size) != metadata[pair['target']]['image_size']:
                    raise ValueError(f'Scope coordinate dimensions do not match the target: pair {i}')
    stats = summarize_semantic_scopes(scopes)
    stats.update(source_count=len(sources), target_count=len(targets),
                 semantic_unit_count=sum(len({s.unit_id for s in values}) for values in scopes.values()),
                 final_branch_count=sum(len(values) for values in scopes.values()),
                 loader_validation='passed')
    return pairs, scopes, stats
