"""Validate config, data, and model directories offline without loading models or running attacks."""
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
    """Report input validation results; data-only can be used without model weights."""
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
            raise RuntimeError('The five-model run requires transformers==4.52.4')
        for spec in config['models']:
            path = resolve_model_path(spec)
            if not (path / 'config.json').is_file() or not any(path.glob('*.safetensors')):
                raise FileNotFoundError(f'{spec["name"]} is missing config.json or safetensors weights')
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
