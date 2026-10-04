"""Verify configuration portability, finalized annotations, and original pair random-stream identities."""
from __future__ import annotations
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import yaml
from gast_attack.config import load_config
from gast_attack.data import bind_semantics_to_rng, get_rng_pair_id
from gast_attack.semantic_scopes import load_semantic_scopes, summarize_semantic_scopes
from gast_attack.view_sampling import sample_semantic_views
ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):

    def setUp(self):
        self.config = yaml.safe_load((ROOT / 'configs/first100.yaml').read_text())
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'config.yaml'
        self.addCleanup(self.temp.cleanup)

    def load(self):
        self.path.write_text(yaml.safe_dump(self.config), encoding='utf-8')
        return load_config(self.path)

    def test_packaged_defaults_and_model_path_expansion(self):
        self.config['models'][0]['path'] = '$GAST_TEST_MODELS/clip'
        with patch.dict(os.environ, {'GAST_TEST_MODELS': 'weights'}):
            result = self.load()
        self.assertEqual(result['models'][0]['path'], str(self.path.parent / 'weights/clip'))
        self.assertEqual(result['data']['expected_pairs'], 100)

    def test_rejects_algorithm_or_model_changes(self):
        original = copy.deepcopy(self.config)
        self.config['attack']['steps'] = 1
        with self.assertRaises(ValueError):
            self.load()
        self.config = original
        self.config['models'][0]['name'] = 'alternate'
        with self.assertRaises(ValueError):
            self.load()

    def test_rejects_invalid_runtime_and_seed(self):
        original = copy.deepcopy(self.config)
        for (key, value) in [('torch_threads', 0), ('hungarian_workers', True)]:
            self.config = copy.deepcopy(original)
            self.config['runtime'][key] = value
            with self.assertRaises(ValueError):
                self.load()
        self.config = original
        self.config['seed'] = True
        with self.assertRaises(ValueError):
            self.load()


class FinalMetadataTests(unittest.TestCase):

    def test_final_subset_identity_and_branch_counts(self):
        full_pairs = json.loads((ROOT / 'metadata/pairs_full1000.json').read_text())
        first_pairs = json.loads((ROOT / 'metadata/pairs_first100.json').read_text())
        self.assertEqual(first_pairs, full_pairs[:100])
        full = load_semantic_scopes(ROOT / 'metadata/semantic_scopes_full1000.json', full_pairs)
        first = load_semantic_scopes(ROOT / 'metadata/semantic_scopes_first100.json', first_pairs)
        self.assertEqual(first, {i: full[i] for i in range(100)})
        self.assertEqual(summarize_semantic_scopes(full)['total_semantics'], 3834)
        self.assertEqual(summarize_semantic_scopes(first)['total_semantics'], 441)
        self.assertEqual({row['pair_index'] for row in full_pairs}, set(range(1000)))

    def test_renumbered_sample_preserves_original_random_stream(self):
        pairs = json.loads((ROOT / 'metadata/pairs_first100.json').read_text())
        scopes = load_semantic_scopes(ROOT / 'metadata/semantic_scopes_first100.json', pairs)
        rng_pair_id = get_rng_pair_id(pairs[2])
        self.assertEqual(rng_pair_id, 112)
        bound = bind_semantics_to_rng(scopes[2], 2, rng_pair_id)
        actual = sample_semantic_views(bound, base_seed=20260508, pair_id=112, step=1)
        reference = sample_semantic_views([replace(branch, pair_id=112) for branch in scopes[2]], base_seed=20260508, pair_id=112, step=1)
        self.assertEqual(actual, reference)
        self.assertTrue(all((branch.pair_id == 2 for branch in scopes[2])))
        wrong = sample_semantic_views(scopes[2], base_seed=20260508, pair_id=2, step=1)
        self.assertNotEqual(actual[0].target_seed, wrong[0].target_seed)
        with self.assertRaises(ValueError):
            bind_semantics_to_rng(scopes[2], 3, 112)
