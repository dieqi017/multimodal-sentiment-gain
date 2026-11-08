import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from s0.compare import pair, predictions, summarize
from s0.data import FIELDS, manifest_rows
from s0.io import write_csv
from s0.model import audio_windows
from s0 import training


class TinyRegressor(nn.Module):
    def __init__(self, kind, config):
        super().__init__()
        self.text = nn.Linear(1, 1, bias=False)
        self.text.weight.data.fill_(0.5)
        self.text.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(1, 1))

    def forward(self, batch):
        values = torch.tensor([[float(sample["text"])] for sample in batch])
        return self.head(self.text(values)).squeeze(-1)


class S0Tests(unittest.TestCase):
    def test_pairing_checks_and_identity(self):
        first = ("valid", 42, "a")
        second = ("valid", 42, "b")
        text = {first: (0.0, 0.8), second: (1.0, 1.0)}
        tav = {second: (1.0, 0.7), first: (0.0, 0.3)}
        result = summarize(pair(text, tav))
        self.assertAlmostEqual(result["delta_mean"], result["mae_t"] - result["mae_tav"])
        self.assertEqual(result["thresholds"]["0.1"]["benefit"]["count"], 1)
        self.assertEqual(result["thresholds"]["0.1"]["harm"]["count"], 1)
        with self.assertRaisesRegex(ValueError, "keys differ"):
            pair(text, {first: tav[first]})
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            pair(text, tav | {first: (0.1, 0.3)})
        with self.assertRaisesRegex(ValueError, "coverage"):
            pair({first: text[first]}, {first: tav[first]}, [
                dict(split="valid", sample_id=key[-1], label=text[key][0]) for key in text
            ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicated.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(training.PREDICTION_FIELDS)
                writer.writerows([("valid", 42, "a", 0, 0.5)] * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                predictions([path])

    def test_audio_keeps_tail(self):
        samples = np.arange(160001)
        windows = audio_windows(samples)
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(400 <= len(window) <= 160000 for window in windows))
        np.testing.assert_array_equal(np.concatenate(windows), samples)

    def test_tail_gradient_and_frozen_parameters(self):
        torch.manual_seed(0)
        model = TinyRegressor("t_only", {})
        frozen = model.text.weight.detach().clone()
        initial = model.head[-1].weight.detach().clone()
        opt = torch.optim.SGD(model.head.parameters(), lr=0.1)
        scheduler = training.lr_schedule(opt, 2, True)
        batches = [[{"text": "1", "label": 0.0}]] * 5
        _, updates = training.train_epoch(model, batches, opt, scheduler, 4, torch.device("cpu"), False)
        self.assertEqual(updates, 2)
        torch.testing.assert_close(model.text.weight, frozen, rtol=0, atol=0)
        self.assertFalse(torch.equal(initial, model.head[-1].weight))

    def test_best_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            rows = [dict.fromkeys(FIELDS, "") | {
                "sample_id": f"v/{i:04d}", "video_id": "v", "clip_id": f"{i:04d}",
                "text": str(i / 12), "label": i / 12,
                "split": "train" if i < 8 else "valid", "profile": "smoke",
            } for i in range(12)]
            write_csv(manifest, FIELDS, rows)
            self.assertEqual(manifest_rows(manifest, "smoke")[0]["clip_id"], "0000")
            config = dict(profile="smoke", epochs=3, patience=3, micro_batch=1,
                          effective_batch=4, encoder_lr=1e-5, head_lr=1e-3)
            full, resumed = root / "full", root / "resumed"
            real_epoch = training.train_epoch
            calls = 0

            def interrupt(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls > 1:
                    raise RuntimeError("test interruption")
                return real_epoch(*args, **kwargs)

            with patch.object(training, "Regressor", TinyRegressor):
                training.train(manifest, config, "t_only", 42, full, "cpu")
                with patch.object(training, "train_epoch", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "test interruption"):
                        training.train(manifest, config, "t_only", 42, resumed, "cpu")
                training.train(manifest, config, "t_only", 42, resumed, "cpu", resume=True)
                with self.assertRaisesRegex(ValueError, "validation split"):
                    training.predict(full / "best.pt", manifest, "test", root / "test.csv", "cpu", True)

            expected = training.load(full / "last.pt")
            actual = training.load(resumed / "last.pt")
            self.assertEqual(expected["history"], actual["history"])
            for name, weight in expected["weights"].items():
                self.assertNotIn("text.", name)
                torch.testing.assert_close(weight, actual["weights"][name], rtol=0, atol=0)
            best = training.load(resumed / "best.pt")
            winner = min(actual["history"], key=lambda row: row["valid_mae"])
            self.assertEqual(best["epoch"], winner["epoch"])
            self.assertEqual(best["valid_mae"], winner["valid_mae"])
            self.assertEqual(json.loads((resumed / "run.json").read_text())["optimizer_steps_this_call"], 4)


if __name__ == "__main__":
    unittest.main()
