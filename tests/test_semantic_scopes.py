"""Verify pair identities, instance retention, and complete input coverage."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from gast_attack.config import load_config
from gast_attack.data import load_dataset
from gast_attack.semantic_scopes import load_semantic_scopes


class LoaderTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'scopes.json'
        self.pairs = [{'index': 0, 'source': '10.png', 'target': '10.jpg'}]
        self.metadata = {'10.jpg': {'image_size': [100, 80], 'num_kept_boxes': 2, 'picked': [{'semantic_unit_id': 'unit', 'candidate_instance': i, 'kept_for_union': True, 'box': [10, 10, 60, 70], 'label': 'object', 'semantic_type': 'entity', 'crop_policy': 'preserve_group', 'score': 0.5} for i in range(2)]}}

    def tearDown(self):
        self.temp.cleanup()

    def load(self):
        self.path.write_text(json.dumps(self.metadata), encoding='utf-8')
        return load_semantic_scopes(self.path, self.pairs)

    def test_instances_and_scores(self):
        first = self.load()
        self.assertEqual(len(first[0]), 2)
        self.assertNotEqual(first[0][0].semantic_id, first[0][1].semantic_id)
        self.assertEqual(first[0][0].original_box_norm, first[0][1].original_box_norm)
        self.metadata['10.jpg']['picked'][0]['score'] = 1000
        self.assertEqual(first, self.load())

    def test_exact_filename(self):
        self.pairs[0]['target'] = '0.jpg'
        with self.assertRaises(ValueError):
            self.load()

    def test_bad_box_and_duplicate_instance_rejected(self):
        original = copy.deepcopy(self.metadata)
        self.metadata['10.jpg']['picked'][0]['box'][2] = 101
        with self.assertRaises(ValueError):
            self.load()
        self.metadata = original
        self.metadata['10.jpg']['picked'][1]['candidate_instance'] = 0
        with self.assertRaises(ValueError):
            self.load()

    @unittest.skipUnless(os.environ.get('GAST_DATA_ROOT'), 'Full-data tests require GAST_DATA_ROOT')
    def test_full1000(self):
        config = load_config(Path(__file__).resolve().parents[1] / 'configs/full1000.yaml')
        (pairs, scopes, stats) = load_dataset(os.environ['GAST_DATA_ROOT'], config)
        self.assertEqual([p['index'] for p in pairs], list(range(1000)))
        self.assertEqual(set(scopes), set(range(1000)))
        self.assertEqual(stats['source_count'], 1000)
        self.assertEqual(stats['target_count'], 1000)
        for (i, values) in scopes.items():
            self.assertTrue(all((s.target_name == pairs[i]['target'] for s in values)))
if __name__ == '__main__':
    unittest.main()
