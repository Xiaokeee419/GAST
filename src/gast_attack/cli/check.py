"""Check output completeness and optionally generate a unified image manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from gast_attack.outputs import check_output_completeness
from gast_attack.serialization import write_frozen_json


def main(argv: list[str] | None = None) -> int:
    """Use exit codes to distinguish complete outputs from missing, failed, or corrupted outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pair-start', type=int, default=0)
    parser.add_argument('--pair-end', type=int, required=True)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args(argv)
    if args.pair_start < 0 or args.pair_end < args.pair_start:
        parser.error('Invalid pair range')
    report, manifest = check_output_completeness(args.output_dir, args.pair_start, args.pair_end)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['complete'] and args.manifest:
        if args.manifest.exists():
            raise FileExistsError('The merged manifest already exists; choose a new path')
        write_frozen_json(args.manifest, manifest)
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
