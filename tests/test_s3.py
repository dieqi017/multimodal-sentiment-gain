import unittest
import numpy as np
from scripts.s2_fit import grid, soft
from scripts.s2_verify import verify_route
from scripts.s3_eval import (action, bootstrap, compare_v2c, curve, decision,
                             diagnostics, rank, outputs, table)


class Evaluation(unittest.TestCase):
    def test_soft_route_and_threshold(self):
        p = np.tile([0., 1., -1.], (6, 1))
        d = np.tile([0.01, -0.01], (6, 1))
        y = soft(p, d, 0.05)
        h = dict(M3=d, M4=d, M5=d, M7=np.zeros((6, 1)), M7_mse=np.zeros((6, 1)),
                 calibrated=p * 0.5)
        params = {key: grid(p, d, y, key == "M6") for key in ("M4", "M5", "M6")}
        lock = dict(parameters=params, R="M6")
        self.assertEqual(verify_route(lock, p, h, y), "M6")
        self.assertEqual(params["M5"]["value"], "inf")
        z, a = outputs(p, y, h, params)
        np.testing.assert_array_equal(a["M5_zero"], 1)
        np.testing.assert_array_equal(a["M5"], 0)
        metrics = table(y, z, a, np.arange(6), route="M6")
        self.assertGreater(metrics["M5"]["minus_R"], 0)
        self.assertEqual(metrics["M6"]["minus_R_ci"], [0., 0.])
        with np.errstate(invalid="ignore"):
            diag = diagnostics(np.arange(6), y, p, h, d, z, a, route="M6", params=params)
        self.assertEqual(diag["raw"]["R_mae"], 0)
        self.assertAlmostEqual(diag["calibrated"]["R_mae"], float(y.mean() / 2))
        self.assertNotIn("actions_R", diag)
        np.testing.assert_array_equal(action(np.array([[0.01, 0], [0, 0.02]]), 0.01), [0, 2])

    def test_paired_versions(self):
        rows = [dict(sample_id=str(i), role="c_main", video_id=str(i),
                     y=0., M2=0.4, M5=0.41) for i in range(4)]
        z = {k: np.full(4, v) for k, v in dict(M2=.39, M6=.38, M8=.39, M9=.4).items()}
        report = compare_v2c(rows, np.zeros(4), z, "M6", rows[::-1])
        self.assertEqual(report["next"], "repeat_seeds")
        self.assertAlmostEqual(report["differences"]["G2_minus_G1"], .02)
        z["M6"][:] = .405
        z["M2"][:] = .42
        z["M8"][:] = z["M9"][:] = .415
        self.assertEqual(compare_v2c(rows, np.zeros(4), z, "M6", rows)["next"], "diagnose")
        with self.assertRaises(AssertionError):
            compare_v2c(rows, np.ones(4), z, "M6", rows)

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
