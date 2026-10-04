"""Verify input preparation, checksum validation, and output protection using temporary synthetic images."""
from __future__ import annotations
from pathlib import Path
import tempfile
import unittest
from PIL import Image
import yaml
from gast_attack.cli.prepare_data import prepare_dataset
from gast_attack.data import file_sha256, load_dataset
from gast_attack.config import load_config
from gast_attack.serialization import write_frozen_json
ROOT = Path(__file__).resolve().parents[1]


class DataPreparationTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('source', 'target', 'metadata'):
            (self.root / name).mkdir()
        Image.new('RGB', (224, 224), (60, 80, 100)).save(self.root / 'source/example.png')
        Image.new('RGB', (320, 240), (100, 80, 60)).save(self.root / 'target/example.jpg')
        config = yaml.safe_load((ROOT / 'configs/first100.yaml').read_text())
        config['data']['expected_pairs'] = 1
        self.config_path = self.root / 'config.yaml'
        self.config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
        self.pairs = [{
            'index': 0,
            'pair_index': 112,
            'source': 'example.png',
            'target': 'example.jpg',
            'source_sha256': file_sha256(self.root / 'source/example.png'),
            'target_sha256': file_sha256(self.root / 'target/example.jpg'),
        }]
        scopes = {'example.jpg': {
            'image_size': [320, 240],
            'num_kept_boxes': 1,
            'picked': [{
                'semantic_unit_id': 'object',
                'candidate_instance': 0,
                'kept_for_union': True,
                'box': [10, 10, 100, 100],
                'label': 'object',
                'semantic_type': 'entity',
                'crop_policy': 'tight_jitter',
            }],
        }}
        write_frozen_json(self.root / 'metadata/pairs_first100.json', self.pairs)
        write_frozen_json(self.root / 'metadata/semantic_scopes_first100.json', scopes)

    def prepare(self):
        return prepare_dataset(
            config_path=self.config_path,
            metadata_dir=self.root / 'metadata',
            source_dir=self.root / 'source',
            target_dir=self.root / 'target',
            output_dir=self.root / 'prepared',
            subset='first100',
        )

    def test_preparation_preserves_encoding_and_identity(self):
        statistics = self.prepare()
        self.assertEqual(statistics['pair_count'], 1)
        self.assertEqual(
            (self.root / 'source/example.png').read_bytes(),
            (self.root / 'prepared/source/example.png').read_bytes(),
        )
        self.assertEqual(
            (self.root / 'target/example.jpg').read_bytes(),
            (self.root / 'prepared/target/example.jpg').read_bytes(),
        )
        (pairs, _, _) = load_dataset(self.root / 'prepared', load_config(self.config_path))
        self.assertEqual(pairs, self.pairs)
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_bad_input_hash_does_not_create_output(self):
        Image.new('RGB', (224, 224)).save(self.root / 'source/example.png')
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.root / 'prepared').exists())

    def test_shared_reference_rejects_conflicting_configuration(self):
        path = self.root / 'reference.json'
        value = {'k_per_pair': {0: 3, 1: 9}}
        write_frozen_json(path, value)
        original = path.read_bytes()
        write_frozen_json(path, value)
        self.assertEqual(original, path.read_bytes())
        with self.assertRaises(RuntimeError):
            write_frozen_json(path, {'changed': True})
        self.assertEqual(original, path.read_bytes())
