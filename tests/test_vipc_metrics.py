import unittest

import torch

from metrics.vipc import metrics_from_distances, squared_distances
from models.condition_encoders import fps_indices


class ViPCMetricTests(unittest.TestCase):
    def test_squared_chamfer_sum_and_fscore(self):
        pred = torch.tensor([[[0., 0., 0.], [0.02, 0., 0.]]])
        gt = torch.tensor([[[0., 0., 0.], [0.10, 0., 0.]]])
        distances = squared_distances(pred, gt)
        metrics = metrics_from_distances(distances.amin(2), distances.amin(1))
        self.assertAlmostEqual(metrics['cd_l2'].item(), 0.0034, places=7)
        self.assertAlmostEqual(metrics['precision'].item(), 1.)
        self.assertAlmostEqual(metrics['recall'].item(), 0.5)
        self.assertAlmostEqual(metrics['f_score'].item(), 2 / 3, places=6)

    def test_threshold_is_strict_and_zero_is_finite(self):
        at_threshold = torch.full((1, 2), 0.001)
        below_threshold = torch.full((1, 2), 0.00099)
        metrics = metrics_from_distances(at_threshold, below_threshold)
        self.assertEqual(metrics['precision'].item(), 0.)
        self.assertEqual(metrics['recall'].item(), 1.)
        self.assertEqual(metrics['f_score'].item(), 0.)
        metrics = metrics_from_distances(at_threshold, at_threshold)
        self.assertEqual(metrics['f_score'].item(), 0.)

    def test_benchmark_fps_starts_at_first_point(self):
        points = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [-2., 0., 0.]]])
        self.assertEqual(fps_indices(points, 2, start_at_first=True).tolist(), [[0, 2]])


if __name__ == '__main__':
    unittest.main()
