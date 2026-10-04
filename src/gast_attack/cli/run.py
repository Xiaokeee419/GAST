"""Run the original five-model GAST method; pair-start and pair-end are inclusive sample indices."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch  # noqa: E402
from gast_attack.attack import GASTAttack  # noqa: E402
from gast_attack.config import load_config  # noqa: E402
from gast_attack.data import load_dataset, get_rng_pair_id, bind_semantics_to_rng  # noqa: E402
from gast_attack.image_io import load_pair_images, save_adversarial_image  # noqa: E402
from gast_attack.models import load_surrogates  # noqa: E402
from gast_attack.outputs import check_output_completeness  # noqa: E402
from gast_attack.randomness import seed_environment  # noqa: E402
from gast_attack.serialization import read_json, write_json_atomic, write_frozen_json  # noqa: E402
from gast_attack.view_sampling import sample_global_crop_schedule  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments shared by the source and installed entry points."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pair-start', type=int, required=True)
    parser.add_argument('--pair-end', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, help='Random seed for models and the Final branch; semantic_seed is specified separately in the config')
    return parser.parse_args(argv)


def run_shard(args: argparse.Namespace) -> None:
    """Run a contiguous sample range with fixed inputs and record complete outputs for each sample."""
    config = load_config(args.config)
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            raise ValueError('seed must be in [0, 2**32)')
        config['seed'] = args.seed
    seed_environment(config['seed'], config['runtime']['torch_threads'])
    pairs, scopes, stats = load_dataset(args.data_root, config)
    if not 0 <= args.pair_start <= args.pair_end < len(pairs):
        raise ValueError('Invalid pair range; both endpoints are inclusive')
    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('The full attack requires an available CUDA device')
    torch.cuda.set_device(torch.device(args.device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_frozen_json(args.output_dir / 'effective_config.json', config)
    write_frozen_json(args.output_dir / 'input_pairs.json', pairs)
    write_frozen_json(
        args.output_dir / 'input_scopes.json',
        read_json(args.data_root / config['data']['semantic_scopes']),
    )
    write_frozen_json(args.output_dir / 'loader_validation.json', stats)
    run_id = f'{args.pair_start:04d}-{args.pair_end:04d}-{os.getpid()}-{time.time_ns()}'
    run = {'run_id': run_id, 'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
           'pair_start': args.pair_start, 'pair_end_inclusive': args.pair_end,
           'device': args.device, 'pid': os.getpid(), 'config_ref': 'effective_config.json'}
    write_json_atomic(args.output_dir / 'runs' / f'{run_id}.json', run)
    models = []
    completed, skipped = [], []
    try:
        models = load_surrogates(config['models'], args.device)
        for pair_id in range(args.pair_start, args.pair_end + 1):
            pair = pairs[pair_id]
            rng_pair_id = get_rng_pair_id(pair)
            pair_dir = args.output_dir / 'pairs' / f'{pair_id:04d}'
            pair_dir.parent.mkdir(exist_ok=True)
            try:
                pair_dir.mkdir()
            except FileExistsError:
                status = read_json(pair_dir / 'status.json') if (pair_dir / 'status.json').is_file() else {}
                if status.get('status') == 'completed' and check_output_completeness(args.output_dir, pair_id, pair_id)[0]['complete']:
                    skipped.append(pair_id)
                    print(f'pair {pair_id} is complete; preserving its outputs', flush=True)
                    continue
                raise RuntimeError(f'pair {pair_id} has running, failed, or incomplete outputs; existing files are preserved. Use a new output directory or archive this pair first')
            state = {'pair_id': pair_id, 'rng_pair_id': rng_pair_id, 'source': pair['source'], 'target': pair['target'],
                     'config_ref': '../../effective_config.json', 'run_id': run_id, 'status': 'running'}
            write_json_atomic(pair_dir / 'status.json', state)
            engine = None
            try:
                source, target, semantic = load_pair_images(args.data_root, config, pair)
                schedule = sample_global_crop_schedule(rng_pair_id, config['seed'], config['attack']['steps'],
                                                       config['views']['global_scale'], config['views']['global_ratio'])
                engine = GASTAttack(models=models, pair_id=rng_pair_id, source=source, global_target=target,
                                    semantic_target=semantic, semantics=bind_semantics_to_rng(scopes[pair_id], pair_id, rng_pair_id), crop_schedule=schedule,
                                    config=config, device=args.device)
                delta = torch.zeros_like(source, device=args.device)
                with (pair_dir / 'steps.jsonl').open('x', encoding='utf-8', buffering=1) as log:
                    for step in range(config['attack']['steps']):
                        result = engine.step(delta, step)
                        delta = result.delta_after
                        result.metrics.update(pair_id=pair_id, rng_pair_id=rng_pair_id)
                        log.write(json.dumps(result.metrics, ensure_ascii=False, allow_nan=False) + '\n')
                        if step in config['runtime']['checkpoint_steps']:
                            write_json_atomic(pair_dir / f'checkpoint_{step:03d}.json', {
                                'metrics': result.metrics, 'semantic_views': result.crop_records,
                                'target_mild': result.target_mild_plan, 'global_crop': schedule[step],
                                'layer_sets': engine.selections})
                        if step % 10 == 0 or step == config['attack']['steps'] - 1:
                            print(
                                f'pair {pair_id}, step {step}, L∞={result.metrics["delta_linf_255"]}/255',
                                flush=True,
                            )
                linf = save_adversarial_image(
                    pair_dir / 'adversarial.png',
                    source,
                    delta,
                    config['attack']['epsilon_255'],
                )
                state.update(status='completed', steps_completed=config['attack']['steps'],
                             saved_linf_255=linf, saved_linf=linf/255.0, image='adversarial.png',
                             semantic_count=len(scopes[pair_id]), completed_utc=datetime.now(timezone.utc).isoformat())
                write_json_atomic(pair_dir / 'status.json', state)
                completed.append(pair_id)
            except BaseException as error:
                state.update(status='failed', error=str(error))
                write_json_atomic(pair_dir / 'status.json', state)
                raise
            finally:
                if engine is not None:
                    engine.close()
        run.update(status='completed', completed=completed, skipped=skipped)
    except BaseException as error:
        run.update(status='failed', error=str(error), completed=completed, skipped=skipped)
        raise
    finally:
        for model in models:
            model.remove_hooks()
        write_json_atomic(args.output_dir / 'runs' / f'{run_id}.json', run)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the specified shard."""
    run_shard(parse_args(argv))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
