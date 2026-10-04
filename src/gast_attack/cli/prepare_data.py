"""按冻结清单从本地图像目录准备 GAST 输入；保持原文件编码。"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from gast_attack.config import load_config
from gast_attack.data import load_dataset, file_sha256, validate_image_filename
from gast_attack.serialization import read_json, write_frozen_json


def prepare_dataset(
    *, config_path: Path, metadata_dir: Path, source_dir: Path, target_dir: Path,
    output_dir: Path, subset: str,
) -> dict:
    """校验本地图像后复制到新目录，拒绝复用或覆盖已有目录。"""
    if output_dir.exists():
        raise FileExistsError(f'数据输出目录已存在：{output_dir}')
    if subset not in ('first100', 'full1000'):
        raise ValueError('subset 必须是 first100 或 full1000')
    config = load_config(config_path)
    pairs = read_json(metadata_dir / f'pairs_{subset}.json')
    scopes = read_json(metadata_dir / f'semantic_scopes_{subset}.json')
    if len(pairs) != config['data']['expected_pairs']:
        raise ValueError('配置 expected_pairs 与所选数据范围不一致')
    for row in pairs:
        for role, folder in (('source', source_dir), ('target', target_dir)):
            filename = validate_image_filename(row[role])
            if file_sha256(folder / filename) != row[f'{role}_sha256']:
                raise ValueError(f'{role} 图像摘要不符：{filename}')
    output_dir.mkdir(parents=True, exist_ok=False)
    for role, folder in (('source', source_dir), ('target', target_dir)):
        destination = output_dir / config['data'][f'{role}_dir']
        destination.mkdir(parents=True, exist_ok=False)
        for row in pairs:
            shutil.copyfile(folder / row[role], destination / row[role])
    write_frozen_json(output_dir / config['data']['pairs'], pairs)
    write_frozen_json(output_dir / config['data']['semantic_scopes'], scopes)
    _, _, statistics = load_dataset(output_dir, config)
    write_frozen_json(output_dir / 'metadata.json', {
        'subset': subset, 'version_id': 'GAST_LOCKED_52_166_283_499_20260916',
        'statistics': statistics,
    })
    return statistics


def main(argv: list[str] | None = None) -> int:
    """准备用户已持有的本地图像；不会访问网络。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--metadata-dir', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--target-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--subset', choices=('first100', 'full1000'), required=True)
    args = parser.parse_args(argv)
    statistics = prepare_dataset(
        config_path=args.config, metadata_dir=args.metadata_dir,
        source_dir=args.source_dir, target_dir=args.target_dir,
        output_dir=args.output_dir, subset=args.subset,
    )
    print(f'输入检查通过：{statistics["pair_count"]} pairs，'
          f'{statistics["final_branch_count"]} semantic branches')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
