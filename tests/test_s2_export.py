import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import s2_export as s2


def sample(key, role, video):
    return dict(sample_id=key, video_id=video, split="train" if role == "b_gain" else "valid",
                role=role, label="0.5", shares_b_gain_video=str(int(role != "c_main")),
                shares_a_fit_video="0", shares_a_early_stop_video="0")


class ExportTests(unittest.TestCase):
    def test_pooling(self):
        values = torch.tensor([1., 99., 3.]).reshape(1, 3, 1).expand(1, 3, 128)
        mask = torch.tensor([[True, False, True]])
        phi = s2.pool([(values + i, mask) for i in range(3)])
        self.assertEqual(phi[0, ::128].tolist(), [2., 3., 4.])
        with self.assertRaises(ValueError):
            s2.pool([(values, ~torch.ones_like(mask))] * 3)
        with self.assertRaises(ValueError):
            s2.pool([(values * np.nan, mask)] * 3)

    def test_roles(self):
        b = sample("1", "b_gain", "x")
        c = sample("2", "c_main", "y")
        overlap = sample("3", "c_b_overlap", "x")
        with patch.object(s2, "ROLES", {key: (1, 1) for key in s2.ROLES}):
            self.assertEqual(s2.partition([overlap, b, c]), ([b], [c, overlap]))
            for wrong in (dict(c, video_id="x"), dict(c, sample_id="1"),
                          dict(c, split="test"), dict(c, shares_b_gain_video="1")):
                with self.assertRaises(ValueError):
                    s2.partition([b, wrong, overlap])

    def test_gain_and_files(self):
        p = np.array([0.25, 0.5, 0.])
        row = sample("a", "b_gain", "x")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            s2.export(out, "B", [row], {"a": p}, {"a": np.ones(384)})
            data = s2.read_csv(out / "B.csv")[0]
            self.assertEqual([float(data[k]) for k in ("delta_A", "delta_V", "m", "r")],
                             [0.25, -0.25, 0.25, 0.25])
            with np.load(out / "B.npz", allow_pickle=False) as z:
                self.assertEqual(z.files, ["sample_id", "phi"])
                self.assertEqual(z["sample_id"].tolist(), ["a"])
                self.assertEqual(z["phi"].shape, (1, 384))
            with self.assertRaises(ValueError):
                s2.export(out, "B", [row], {"a": p}, {})
        with self.assertRaises(ValueError):
            s2.targets(0, [0., np.inf, 0.])

    def test_reload(self):
        row = sample("a", "c_main", "x")
        ref = dict(row, seed="42", pred_T="0.5")
        p = {"a": np.array([0.5])}
        self.assertEqual(s2.compare([row], [ref], p, ["T"]), {"T": 0.})
        for invalid in ([ref, ref], [dict(ref, pred_T="0.501")], [dict(ref, seed="7")]):
            with self.assertRaises(ValueError):
                s2.compare([row], invalid, p, ["T"])
