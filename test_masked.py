"""Offline tests with synthetic inputs, not benchmark predictions."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from model import GIMFv21Predictor, GIMFv3Predictor
from check_dataset import sequence_edges


def batch(regions=16):
    return [SimpleNamespace(drug_id=torch.arange(3), target_id=torch.arange(3)),
            torch.randn(3, 128), torch.randn(3, 128), torch.randn(3, 8, 256),
            torch.randn(3, 8, 256), torch.randn(3, 3, 128), torch.randn(3, 3, 128),
            torch.randn(3, regions, 256), torch.randn(3, regions, 3),
            torch.ones(3, regions, dtype=torch.bool), torch.rand(3, regions, 1)]


class MaskedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        torch.set_num_threads(1)

    def test_sequence_adjacency(self):
        edges = sequence_edges(4128)
        self.assertEqual(edges.shape, (12382, 2))
        self.assertEqual(len(np.unique(edges, axis=0)), len(edges))
        self.assertTrue((np.abs(edges[:, 0] - edges[:, 1]) <= 1).all())

    def test_mixed_batch(self):
        for cls in [GIMFv21Predictor, GIMFv3Predictor]:
            m = cls().eval()
            self.assertEqual((m.selection_temperature, m.max_geometry_ratio), (0.1, 0.12))
            args = batch()
            with torch.no_grad():
                baseline = m(*args)[0].clone()
                args[9][1] = False
                y = m(*args)[0].clone()
                self.assertTrue(torch.equal(baseline[[0, 2]], y[[0, 2]]))
                self.assertFalse(m.last_pocket_mask[1].any())
                self.assertTrue((m.last_pocket_indices[1] == -1).all())
                for value in (m.last_geometry_gate, m.last_geometry_update_ratio,
                              m.last_geometry_reliability, m.last_pocket_weights):
                    self.assertEqual(value[1].abs().max().item(), 0.)
                self.assertTrue(torch.allclose(m.last_selection_entropy_loss,
                                               m.last_selection_entropy[[0, 2]].mean()))
                if cls is GIMFv3Predictor:
                    self.assertEqual(m.last_structure_unique_targets, 2)
                    contrast = m.last_structure_contrastive_loss.clone()
                for i in (7, 8, 10):
                    args[i][1].zero_()
                self.assertTrue(torch.equal(m(*args)[0], y))
                if cls is GIMFv3Predictor:
                    self.assertTrue(torch.equal(contrast, m.last_structure_contrastive_loss))

    def test_empty_batch_backward(self):
        m = GIMFv3Predictor()
        args = batch()
        args[9].zero_()
        out = m(*args)[0]
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(m.last_selection_entropy_loss.item(), 0.)
        self.assertEqual(m.last_structure_contrastive_loss.item(), 0.)
        (out.square().mean()+m.last_selection_entropy_loss+m.last_structure_contrastive_loss).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))


if __name__ == "__main__":
    unittest.main()
