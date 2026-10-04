"""Verify output handling for a CPU source and CUDA delta, including the actual PNG perturbation."""
import os
from pathlib import Path
import tempfile
import unittest
import torch
from torchvision.utils import save_image
from gast_attack.image_io import save_adversarial_image


class ImageOutputTests(unittest.TestCase):

    def check_device(self, device):
        source = torch.full((1, 3, 224, 224), 128.0)
        delta = torch.full_like(source, 16.0, device=device)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'adversarial.png'
            self.assertEqual(save_adversarial_image(path, source, delta, 16), 16)
            self.assertTrue(path.is_file())
            self.assertFalse(list(path.parent.glob('*.tmp*')))

    def test_cpu(self):
        self.check_device('cpu')

    @unittest.skipUnless(
        os.environ.get('GAST_TEST_CUDA') == '1' and torch.cuda.is_available(),
        'CUDA tests must be explicitly enabled',
    )
    def test_mixed_cpu_cuda(self):
        self.check_device('cuda:0')

    def test_matches_frozen_png_rule(self):
        torch.manual_seed(17)
        source = torch.randint(0, 256, (1, 3, 224, 224)).float()
        delta = torch.randint(-16, 17, source.shape).float()
        if os.environ.get('GAST_TEST_CUDA') == '1' and torch.cuda.is_available():
            delta = delta.cuda()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_image(
                torch.clamp((source.cpu() + delta.detach().cpu()) / 255.0, 0.0, 1.0),
                root / 'reference.png',
            )
            save_adversarial_image(root / 'actual.png', source, delta, 16)
            self.assertEqual(
                (root / 'reference.png').read_bytes(),
                (root / 'actual.png').read_bytes(),
            )
if __name__ == '__main__':
    unittest.main()
