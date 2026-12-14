import unittest

import numpy as np
import torch

from s1.diagnostics import paired, summarize
from s1.model import DominantPath, compress_audio, padded


class S1Tests(unittest.TestCase):
    def test_audio_order_and_tail(self):
        short = torch.ones(24, 8, dtype=torch.bfloat16)
        long = torch.arange(65, dtype=torch.bfloat16).reshape(-1, 1).repeat(1, 8)
        items = [compress_audio(x, 32) for x in (short, long)]
        values, mask = padded(items)
        reverse, _ = padded(items[::-1])
        self.assertEqual(values.dtype, torch.float32)
        torch.testing.assert_close(values, reverse.flip(0))
        self.assertEqual(mask.sum(1).tolist(), [24, 32])
        self.assertEqual(values[1, -1, 0].item(), 63.5)

    def test_padding_does_not_affect_predictions(self):
        path = DominantPath(dict(projection_dim=8, attention_heads=2,
                                 regression_hidden_dim=8, dropout=0.1)).eval()
        inputs = [padded([torch.randn(n, 8), torch.randn(6, 8)]) for n in (2, 3, 4)]
        with torch.no_grad():
            expected = path(inputs[0], inputs[1:])
            for values, mask in inputs:
                values[~mask] = 1000
            torch.testing.assert_close(path(inputs[0], inputs[1:]), expected)

    def test_paired_diagnostics(self):
        rows = [dict(sample_id=i, video_id=i, label=i, role="c_main", split="valid",
                     shares_a_fit_video=1, shares_a_early_stop_video=0, shares_b_gain_video=0)
                for i in (-1, 0, 1)]
        paths = {i: np.array([i, -i, 0.]) for i in (-1, 0, 1)}
        concat = {i: np.array([0.]) for i in paths}
        result = paired(rows, paths, concat, 42)
        stats = summarize(result, "Fixed-V", 42)
        metrics = {item["method"]: item for item in stats["metrics"]}
        self.assertIsNone(metrics["Concat-TAV"]["pearson_label"])
        self.assertAlmostEqual(metrics["Fixed-A"]["pearson_label"], -1)
        self.assertAlmostEqual(metrics["Oracle"]["gain_vs_best_fixed"], 2 / 3)
        self.assertAlmostEqual(metrics["Mean-3"]["mae"], 2 / 3)
        with self.assertRaises(ValueError):
            paired(rows[:-1], paths, concat, 42)
