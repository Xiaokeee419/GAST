"""离线检查配置、数据和模型目录，不加载模型或执行攻击。"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

from gast_attack.config import load_config
from gast_attack.data import load_dataset
from gast_attack.serialization import write_frozen_json


def main(argv: list[str] | None = None) -> int:
    """输出输入检查报告；data-only 可在没有模型权重时使用。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-only', action='store_true')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    _, _, statistics = load_dataset(args.data_root, config)
    report = {'status': 'passed', 'data': statistics, 'models': {}}
    if not args.data_only:
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        from gast_attack.models import resolve_model_path
        version = importlib.metadata.version('transformers')
        if version != '4.52.4':
            raise RuntimeError('五模型运行需要 transformers==4.52.4')
        for spec in config['models']:
            path = resolve_model_path(spec)
            if not (path / 'config.json').is_file() or not any(path.glob('*.safetensors')):
                raise FileNotFoundError(f'{spec["name"]} 缺少 config.json 或 safetensors 权重')
            report['models'][spec['name']] = {
                'resolved_path': str(path), 'revision': spec['revision'],
                'expected_layers': spec['expected_layers'],
            }
    if args.output:
        write_frozen_json(args.output, report)
    displayed = {**report, 'data': {k: v for k, v in statistics.items() if k != 'k_per_pair'}}
    print(json.dumps(displayed, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
