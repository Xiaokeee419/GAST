"""配对身份、语义输入与图像完整性。"""
from __future__ import annotations
from pathlib import Path
from dataclasses import replace
import hashlib
from typing import Any, Sequence
from PIL import Image
from .serialization import read_json
from .semantic_scopes import SemanticBranch, load_semantic_scopes, summarize_semantic_scopes


def validate_image_filename(value: str) -> str:
    """检查清单中的图像名称为单个文件名。"""
    if not isinstance(value, str) or not value or Path(value).name != value or '/' in value or '\\' in value:
        raise ValueError(f'输入必须是单独的文件名：{value!r}')
    return value


def file_sha256(path: str | Path) -> str:
    """流式计算文件摘要，核对图像与输入清单是否一致。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_rng_pair_id(pair: dict[str, Any]) -> int:
    """取得原配对顺序中的身份，保留重新编号之前的随机流。"""
    value = pair.get("pair_index", pair["index"])
    if type(value) is not int or value < 0:
        raise ValueError("pair_index 必须为非负整数")
    return value


def bind_semantics_to_rng(
    semantics: Sequence[SemanticBranch], sample_id: int, rng_pair_id: int
) -> tuple[SemanticBranch, ...]:
    """复制分支并绑定原随机流身份，保留输入清单的样本身份。"""
    if not semantics or any(branch.pair_id != sample_id for branch in semantics):
        raise ValueError("语义分支与 sample_id 不一致")
    return tuple(replace(branch, pair_id=rng_pair_id) for branch in semantics)


def load_dataset(
    data_root: str | Path, config: dict[str, Any], *, validate_images: bool = True
) -> tuple[list[dict[str, Any]], dict[int, tuple[SemanticBranch, ...]], dict[str, Any]]:
    """检查配对和语义输入；可校验图像尺寸与清单中提供的摘要。"""
    root = Path(data_root)
    data = config['data']
    pairs = read_json(root / data['pairs'])
    if not isinstance(pairs, list) or len(pairs) != int(data['expected_pairs']):
        raise ValueError('pair 数量与配置不一致')
    sources, targets, rng_ids = set(), set(), set()
    for i, pair in enumerate(pairs):
        if not isinstance(pair, dict) or type(pair.get('index')) is not int or pair['index'] != i:
            raise ValueError(f'pair index 与 manifest 行顺序不符：{i}')
        if not {'index', 'source', 'target'} <= set(pair) or set(pair) - {
            'index', 'pair_index', 'source', 'target', 'source_sha256', 'target_sha256'
        }:
            raise ValueError(f'pair 字段不符：{i}')
        rng_pair_id = get_rng_pair_id(pair)
        if rng_pair_id in rng_ids:
            raise ValueError('pair_index 重复')
        rng_ids.add(rng_pair_id)
        source, target = validate_image_filename(pair['source']), validate_image_filename(pair['target'])
        if source in sources or target in targets:
            raise ValueError('pair source/target 重复')
        sources.add(source)
        targets.add(target)
    scopes = load_semantic_scopes(root / data['semantic_scopes'], pairs)
    metadata = read_json(root / data['semantic_scopes'])
    if set(metadata) != targets:
        raise ValueError('scopes 与 target 文件名集合不一致')
    for dirname, expected in ((data['source_dir'], sources), (data['target_dir'], targets)):
        directory = root / dirname
        actual = {p.name for p in directory.iterdir() if p.is_file()}
        if actual != expected:
            raise ValueError(f'{dirname} 文件集合与 manifest 不一致')
    if validate_images:
        for i, pair in enumerate(pairs):
            for role in ('source', 'target'):
                expected_hash = pair.get(f'{role}_sha256')
                image_path = root / data[f'{role}_dir'] / pair[role]
                if expected_hash is not None and file_sha256(image_path) != expected_hash:
                    raise ValueError(f'{role} 图像摘要与 manifest 不一致：pair {i}')
            with Image.open(root / data['source_dir'] / pair['source']) as image:
                image.load()
                if image.size != (224, 224):
                    raise ValueError(f'source 必须为 224×224：pair {i}')
            with Image.open(root / data['target_dir'] / pair['target']) as image:
                image.load()
                if list(image.size) != metadata[pair['target']]['image_size']:
                    raise ValueError(f'scope 坐标尺寸与目标不符：pair {i}')
    stats = summarize_semantic_scopes(scopes)
    stats.update(source_count=len(sources), target_count=len(targets),
                 semantic_unit_count=sum(len({s.unit_id for s in values}) for values in scopes.values()),
                 final_branch_count=sum(len(values) for values in scopes.values()),
                 loader_validation='passed')
    return pairs, scopes, stats
