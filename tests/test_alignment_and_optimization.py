"""Verify CFPA, layer means, gradients, and per-semantic momentum against independent direct mathematical implementations."""
import itertools
import unittest
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from gast_attack.patch_alignment import HungarianMatcher, solve_hungarian_assignment
from gast_attack.hierarchy_alignment import compute_hierarchy_wide_alignment, get_hierarchy_layers
from gast_attack.optimization import normalize_semantic_gradient, aggregate_semantic_gradients
from gast_attack.attack import projected_sign_step


class EquivalenceTests(unittest.TestCase):

    def test_assignment_is_optimal_and_covers_all(self):
        matrix = np.asarray([[1, 7, 2], [6, 0, 3], [4, 2, 5]], dtype=np.float32)
        (rows, cols) = solve_hungarian_assignment(matrix)
        best = max((sum((matrix[p[j], j] for j in range(3))) for p in itertools.permutations(range(3))))
        self.assertEqual(float(matrix[rows, cols].sum()), float(best))
        self.assertEqual(cols.tolist(), [0, 1, 2])
        self.assertEqual(len(set(rows)), 3)

    def test_loss_and_gradient_against_independent_reference(self):
        torch.manual_seed(9)
        adv = {i: torch.randn(1, 7, 5, requires_grad=True) for i in (2, 3, 4)}
        target = {i: torch.randn(1, 7, 5) for i in adv}
        pool = HungarianMatcher(2)
        try:
            (actual, _, _, _) = compute_hierarchy_wide_alignment(
                adv,
                target,
                list(adv),
                pool,
                {'feature': 1.0, 'cls': 0.5, 'cfpa': 1.5},
            )
            reference = []
            for i in adv:
                (a, b) = (adv[i][0], target[i][0])
                cls = 1 - F.cosine_similarity(a[:1], b[:1], dim=-1).mean()
                matrix = F.normalize(a[1:], dim=-1) @ F.normalize(b[1:], dim=-1).T
                (r, c) = linear_sum_assignment(-matrix.detach().float().numpy())
                order = np.argsort(c, kind='stable')
                patch = 1 - matrix[r[order], c[order]].mean()
                reference.append(0.5 * cls + 1.5 * patch)
            expected = torch.stack(reference).mean()
            self.assertTrue(torch.equal(actual, expected))
            ga = torch.autograd.grad(actual, list(adv.values()), retain_graph=True)
            gb = torch.autograd.grad(expected, list(adv.values()))
            for (a, b) in zip(ga, gb):
                self.assertTrue(torch.equal(a, b))
        finally:
            pool.close()

    def test_independent_momentum_and_update(self):
        owners = [(2, 'one'), (2, 'two')]
        state = {}
        reference = {}
        delta = torch.zeros(1, 3, 4, 4)
        for step in range(4):
            raw = torch.arange(96, dtype=torch.float32).reshape(2, 3, 4, 4) - step - 40
            normalized = normalize_semantic_gradient(raw)
            expected = raw / (raw.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
            self.assertTrue(torch.equal(normalized, expected))
            for (i, key) in enumerate(owners):
                reference[key] = expected[i] if key not in reference else 0.9 * reference[key] + expected[i]
            (fused, state) = aggregate_semantic_gradients(normalized, owners, state)
            self.assertTrue(torch.equal(
                fused,
                torch.stack(list(reference.values())).mean(0).unsqueeze(0),
            ))
            final = torch.full_like(delta, 0.07)
            new = projected_sign_step(delta, fused + final, 1, 16)
            self.assertTrue(torch.equal(new, (delta - (fused + final).sign()).clamp(-16, 16)))
            delta = new

    def test_layer_set_is_derived(self):

        class Model:

            def visual_blocks(self):
                return list(range(16))
        self.assertEqual(get_hierarchy_layers(Model()), list(range(4, 15)))
if __name__ == '__main__':
    unittest.main()
