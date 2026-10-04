"""Verify view dimensions, scope policies, and independent random streams across checkpoints."""
import random
import unittest
import torch
from torchvision.transforms import InterpolationMode
from gast_attack.semantic_scopes import SemanticBranch
from gast_attack.view_sampling import (
    sample_semantic_views,
    resize_crop_batch,
    sample_scope_guided_crop,
    sample_global_crop_schedule,
)


class ViewTests(unittest.TestCase):

    def test_checkpoints_and_rng_isolation(self):
        branch = SemanticBranch(
            0,
            '0.jpg',
            's::instance=0',
            's',
            0,
            'object',
            'entity',
            'tight_jitter',
            (0.2, 0.2, 0.8, 0.8),
        )
        image = torch.arange(3 * 224 * 224, dtype=torch.float32).reshape(1, 3, 224, 224)
        torch.manual_seed(1)
        before = torch.get_rng_state().clone()
        crops = []
        for step in (0, 99, 100, 199, 200, 299):
            record = sample_semantic_views(
                [branch],
                base_seed=20260508,
                pair_id=0,
                step=step + 1,
            )[0]
            for crop in (record.target_crop, record.source_crop):
                output = resize_crop_batch(image, [crop], interpolation=InterpolationMode.BILINEAR)
                self.assertEqual(tuple(output.shape), (1, 3, 224, 224))
            crops.append(record.target_crop)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertGreater(len(set(crops)), 1)

    def test_preservation_and_global(self):
        box = [12.0, 20.0, 210.0, 205.0]
        for policy in ('preserve_group', 'preserve_participants'):
            (top, left, height, width) = sample_scope_guided_crop(
                base_param=(1, 2, 120, 130),
                candidate={'box': box, 'crop_policy': policy},
                img_w=224,
                img_h=224,
                jitter_ratio=0.1,
                rng=random.Random(4),
            )
            self.assertLessEqual(left, box[0])
            self.assertLessEqual(top, box[1])
            self.assertGreaterEqual(left + width, box[2])
            self.assertGreaterEqual(top + height, box[3])
        self.assertEqual(
            sample_scope_guided_crop(
                base_param=(1, 2, 120, 130),
                candidate={'crop_policy': 'global_mild'},
                img_w=224,
                img_h=224,
                jitter_ratio=0.1,
            ),
            (0, 0, 224, 224),
        )

    def test_shard_independent_schedule(self):
        args = dict(seed=2023, steps=300, scale=(0.5, 0.9), ratio=(0.75, 4 / 3))
        first = sample_global_crop_schedule(7, **args)
        sample_global_crop_schedule(3, **args)
        self.assertEqual(first, sample_global_crop_schedule(7, **args))
if __name__ == '__main__':
    unittest.main()
