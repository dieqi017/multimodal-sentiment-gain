import unittest
import numpy as np
from scripts.s2_audit import folds
from scripts.s2_fit import fit, grid, hard, soft, calibration


class FitTests(unittest.TestCase):
    def test_folds(self):
        v = np.repeat(np.arange(32), np.arange(1, 33))
        f = folds(v)
        np.testing.assert_array_equal(f, folds(v[::-1])[::-1])
        for k in range(1, 5):
            self.assertEqual(len(set(v[f == k])), 8)
            self.assertFalse(set(v[f == k]) & set(v[f != k]))

    def test_decisions(self):
        p = np.tile([0.0, 1.0, -1.0], (4, 1))
        d = np.array([[0.1, 0.1], [0.1, 0], [0.2, 0], [0, 0.2]])
        np.testing.assert_array_equal(hard(p, d, 0.1), [0.0, 0.0, 1.0, -1.0])
        np.testing.assert_allclose(soft(p, d * 0, 0.002), p.mean(1))
        self.assertEqual(grid(p, d * 0, p[:, 0])["value"], "inf")
        self.assertEqual(grid(p, d * 0, p[:, 0], True)["value"], 0.2)
        np.testing.assert_allclose(calibration(p, np.arange(4))[:, 1], 1.5)

    def test_heldout_exclusion(self):
        x = np.arange(12.0).reshape(6, 2)
        x[:, 0] = 1
        y = x.copy()
        args = (np.arange(5), np.array([5]), [1, 2])
        p, state = fit(x, y, *args)
        y[5] = 1e5
        q, _ = fit(x, y, *args)
        np.testing.assert_array_equal(p[2], q[2])
        self.assertEqual(state["scale"][0], 1)
        self.assertEqual(state["mean"][1], 5)
