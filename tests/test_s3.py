import unittest
import numpy as np
from scripts.s3_eval import action, bootstrap, curve, decision, rank, outputs, table


class Evaluation(unittest.TestCase):
    def test_ranking(self):
        np.testing.assert_array_equal(rank(np.array([3, 1, 1])), [2, 0.5, 0.5])
        ids = np.array(["z", "a", "b"])
        pred = np.array([0.0, 2.0, 1.0])
        result = list(
            curve(ids, np.zeros(3), np.ones(3), pred, np.ones(3), np.ones(3, bool))
        )
        self.assertEqual(result[0][-1], "N/A")
        self.assertEqual(result[1][-2:], [1.0, 1.0])
        self.assertEqual(result[-1][4], 0)
        self.assertEqual(result[-1][-2], 1 / 3)

    def test_video_weighting(self):
        e = np.array([[0.0, 1.0], [0.0, 1.0], [3.0, 4.0]])
        boot = bootstrap(e, np.array(["a", "a", "b"]))
        np.testing.assert_array_equal(np.unique(boot[:, 0]), [0, 1, 3])
        np.testing.assert_allclose(boot[:, 1] - boot[:, 0], 1)

    def test_gate(self):
        t = {
            "M5": {"gain_mean": 0.005, "gain_mean_ci": [0.001, 0.02]},
            "M8": {"minus_R": 0},
            "M9": {"minus_R": 0.001},
        }
        self.assertEqual(decision(t), "V1")
        t["M9"]["minus_R"] = -1e-8
        self.assertEqual(decision(t), "V2-C")
        t["M9"]["minus_R"] = 0
        t["M5"]["gain_mean_ci"][0] = 0
        self.assertEqual(decision(t), "V2-C")

    def test_actions(self):
        d = np.array([[0, -1], [1, 1], [0, 1], [1, -1]], float)
        np.testing.assert_array_equal(action(d, 0), [0, 0, 2, 1])
        p = np.tile([0.0, 0.0, 3.0], (4, 1))
        h = dict(
            M3=d,
            M4=d,
            M5=d,
            M7=np.array([0, 1, 3, -2])[:, None],
            M7_mse=np.zeros((4, 1)),
        )
        z, a = outputs(
            p,
            np.zeros(4),
            h,
            {k: dict(value=v) for k, v in zip(("M4", "M5", "M6"), (0.002, 0, 0.002))},
        )
        np.testing.assert_array_equal(z["M8"], [1, 2, 3, 0])
        np.testing.assert_array_equal(z["M9"], [1, 3, 3, 0])
        t = table(np.zeros(4), z, a)
        self.assertEqual(t["M5"]["changed"], 2)
        self.assertEqual(t["M5"]["harm_rate"], 0.5)
