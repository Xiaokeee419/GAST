"""Completed status must correspond to a real image, a complete step sequence, and a unique pair."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from PIL import Image
from gast_attack.serialization import write_json_atomic
from gast_attack import outputs as completion


class CompletionTests(unittest.TestCase):

    def test_missing_duplicate_failure_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pair = root / 'pairs/0000'
            pair.mkdir(parents=True)
            write_json_atomic(
                root / 'input_pairs.json',
                [
                    {'index': 0, 'source': '0.png', 'target': '0.jpg'},
                    {'index': 1, 'source': '1.png', 'target': '1.jpg'},
                ],
            )
            write_json_atomic(
                root / 'effective_config.json',
                {'attack': {'steps': 300, 'epsilon_255': 16}},
            )
            write_json_atomic(
                pair / 'status.json',
                {
                    'pair_id': 0,
                    'source': '0.png',
                    'target': '0.jpg',
                    'status': 'completed',
                    'steps_completed': 300,
                    'saved_linf_255': 16,
                    'config_ref': '../../effective_config.json',
                    'image': 'adversarial.png',
                },
            )
            Image.new('RGB', (224, 224)).save(pair / 'adversarial.png')
            (pair / 'steps.jsonl').write_text(''.join((json.dumps({'step': i, 'pair_id': 0}) + '\n' for i in range(300))))
            (report, _) = completion.check_output_completeness(root, 0, 0)
            self.assertTrue(report['complete'])
            (report, _) = completion.check_output_completeness(root, 0, 1)
            self.assertEqual(report['missing_pair'], [1])
            shutil.copytree(pair, root / 'pairs/duplicate')
            (report, _) = completion.check_output_completeness(root, 0, 0)
            self.assertEqual(report['duplicate_pair'], [0])
            shutil.rmtree(root / 'pairs/duplicate')
            write_json_atomic(root / 'pairs/0001/status.json', {'pair_id': 1, 'status': 'failed'})
            (report, _) = completion.check_output_completeness(root, 0, 1)
            self.assertEqual(report['failed_pair'], [1])
            (pair / 'steps.jsonl').write_text(json.dumps({'step': 0, 'pair_id': 0}) + '\n')
            (report, _) = completion.check_output_completeness(root, 0, 1)
            self.assertTrue(report['invalid'])


class RandomIdentityOutputTests(unittest.TestCase):

    def test_inconsistent_rng_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pair = root / 'pairs/0000'
            pair.mkdir(parents=True)
            write_json_atomic(
                root / 'input_pairs.json',
                [{'index': 0, 'pair_index': 112, 'source': '2.png', 'target': '2.jpg'}],
            )
            write_json_atomic(
                root / 'effective_config.json',
                {'attack': {'steps': 1, 'epsilon_255': 16}},
            )
            state = {
                'pair_id': 0,
                'rng_pair_id': 112,
                'source': '2.png',
                'target': '2.jpg',
                'status': 'completed',
                'steps_completed': 1,
                'saved_linf_255': 0,
                'config_ref': '../../effective_config.json',
                'image': 'adversarial.png',
            }
            write_json_atomic(pair / 'status.json', state)
            Image.new('RGB', (224, 224)).save(pair / 'adversarial.png')
            (pair / 'steps.jsonl').write_text(json.dumps({'step': 0, 'pair_id': 0, 'rng_pair_id': 2}) + chr(10))
            (report, _) = completion.check_output_completeness(root, 0, 0)
            self.assertFalse(report['complete'])
            (pair / 'steps.jsonl').write_text(json.dumps({'step': 0, 'pair_id': 0, 'rng_pair_id': 112}) + chr(10))
            self.assertTrue(completion.check_output_completeness(root, 0, 0)[0]['complete'])
