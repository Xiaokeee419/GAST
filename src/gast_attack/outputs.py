"""检查输出身份、图像和完整迭代记录。"""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
from PIL import Image
from .serialization import read_json


def check_output_completeness(
    output_dir: str | Path, pair_start: int, pair_end: int
) -> tuple[dict, list[dict]]:
    """返回完整性报告与按样本编号排序的图像清单。"""
    if pair_start < 0 or pair_end < pair_start:
        raise ValueError('pair 范围无效')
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
                raise ValueError('pair_id 必须为整数')
            counts[pair_id] += 1
            if row['status'] == 'failed':
                failed.add(pair_id)
            if row['status'] == 'completed':
                if not isinstance(row['image'], str) or Path(row['image']).name != row['image']:
                    raise ValueError('图像引用必须为当前 pair 目录中的文件名')
                image = path.parent / row['image']
                if not image.is_file() or image.stat().st_size == 0:
                    raise ValueError('完成状态缺少图像')
                with Image.open(image) as pixels:
                    if pixels.format != 'PNG' or pixels.size != (224,224) or pixels.mode != 'RGB':
                        raise ValueError('输出不是 RGB 224×224 PNG')
                    pixels.verify()
                if config is None or row['steps_completed'] != config['attack']['steps']:
                    raise ValueError('steps 与配置不一致')
                with (path.parent / 'steps.jsonl').open(encoding='utf-8') as handle:
                    step_rows = [json.loads(line) for line in handle if line.strip()]
                if [r['step'] for r in step_rows] != list(range(config['attack']['steps'])) or any(r['pair_id'] != pair_id for r in step_rows):
                    raise ValueError('逐步日志不完整、重复或混入其他 pair')
                if pairs is None or not 0 <= pair_id < len(pairs) or any(row[key] != pairs[pair_id][key] for key in ('source', 'target')):
                    raise ValueError('pair 身份与输入 manifest 不一致')
                if 'pair_index' in pairs[pair_id]:
                    rng_pair_id = pairs[pair_id]['pair_index']
                    if row.get('rng_pair_id') != rng_pair_id or any(
                        r.get('rng_pair_id') != rng_pair_id for r in step_rows
                    ):
                        raise ValueError('随机流身份与输入 manifest 不一致')
                if (path.parent / row['config_ref']).resolve() != (root / 'effective_config.json').resolve():
                    raise ValueError('配置引用不一致')
                if not 0 <= row['saved_linf_255'] <= config['attack']['epsilon_255']:
                    raise ValueError('L∞ 记录越界')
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
