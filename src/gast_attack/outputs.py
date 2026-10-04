"""Validate output identities, images, and complete iteration records."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
from PIL import Image
from .serialization import read_json


def check_output_completeness(
    output_dir: str | Path, pair_start: int, pair_end: int
) -> tuple[dict, list[dict]]:
    """Return a completeness report and an image manifest sorted by sample index."""
    if pair_start < 0 or pair_end < pair_start:
        raise ValueError('Invalid pair range')
    root = Path(output_dir)
    expected = set(range(pair_start, pair_end + 1))
    counts, completed, failed, invalid, manifest = Counter(), set(), set(), [], []
    pairs = read_json(root / 'input_pairs.json') if (root / 'input_pairs.json').exists() else None
    config = read_json(root / 'effective_config.json') if (root / 'effective_config.json').exists() else None
    for path in sorted((root / 'pairs').rglob('status.json')):
        try:
            row = read_json(path)
            pair_id = row['pair_id']
            if isinstance(pair_id, bool) or not isinstance(pair_id, int):
                raise ValueError('pair_id must be an integer')
            counts[pair_id] += 1
            if row['status'] == 'failed':
                failed.add(pair_id)
            if row['status'] == 'completed':
                if not isinstance(row['image'], str) or Path(row['image']).name != row['image']:
                    raise ValueError('Image references must be filenames within the current pair directory')
                image = path.parent / row['image']
                if not image.is_file() or image.stat().st_size == 0:
                    raise ValueError('Completed status is missing its image')
                with Image.open(image) as pixels:
                    if pixels.format != 'PNG' or pixels.size != (224,224) or pixels.mode != 'RGB':
                        raise ValueError('Output is not an RGB 224x224 PNG')
                    pixels.verify()
                if config is None or row['steps_completed'] != config['attack']['steps']:
                    raise ValueError('steps does not match the configuration')
                with (path.parent / 'steps.jsonl').open(encoding='utf-8') as handle:
                    step_rows = [json.loads(line) for line in handle if line.strip()]
                if [r['step'] for r in step_rows] != list(range(config['attack']['steps'])) or any(r['pair_id'] != pair_id for r in step_rows):
                    raise ValueError('Step logs are incomplete, duplicated, or contain records from other pairs')
                if pairs is None or not 0 <= pair_id < len(pairs) or any(row[key] != pairs[pair_id][key] for key in ('source', 'target')):
                    raise ValueError('Pair identity does not match the input manifest')
                if 'pair_index' in pairs[pair_id]:
                    rng_pair_id = pairs[pair_id]['pair_index']
                    if row.get('rng_pair_id') != rng_pair_id or any(
                        r.get('rng_pair_id') != rng_pair_id for r in step_rows
                    ):
                        raise ValueError('Random-stream identity does not match the input manifest')
                if (path.parent / row['config_ref']).resolve() != (root / 'effective_config.json').resolve():
                    raise ValueError('Configuration references do not match')
                if not 0 <= row['saved_linf_255'] <= config['attack']['epsilon_255']:
                    raise ValueError('Recorded L-infinity perturbation exceeds the bound')
                completed.add(pair_id)
                if pair_id in expected:
                    manifest.append({
                        'pair_id':pair_id,
                        'source':row['source'],
                        'target':row['target'],
                        'image':str(image.relative_to(root)),
                    })
        except (KeyError, ValueError, TypeError, OSError) as error:
            invalid.append({'path': str(path.relative_to(root)), 'error': str(error)})
    duplicates = sorted(k for k,v in counts.items() if v > 1)
    missing = sorted(expected - completed)
    report = {'completed_count':len(expected & completed), 'expected_count':len(expected),
              'missing_pair':missing, 'duplicate_pair':duplicates, 'failed_pair':sorted(failed), 'invalid':invalid,
              'complete':not missing and not duplicates and not failed and not invalid}
    return report, sorted(manifest, key=lambda r:r['pair_id'])
