import unittest
from unittest.mock import patch

import torch
from torch import nn

from s1.interventions import measure, perturb, summarize
from s1.model import DominantPath, S1Regressor, V2CPath, masked_rms_norm, padded


class ProjectedModel(nn.Module):
    """使用真实的三路交互，跳过需要下载权重的编码器。"""

    predict_projected = S1Regressor.predict_projected

    def __init__(self, path_type, sequences):
        super().__init__()
        self.kind = "paths"
        self.inputs = sequences
        config = dict(projection_dim=128, attention_heads=4, regression_hidden_dim=128, dropout=0.1)
        self.paths = nn.ModuleList(path_type(config) for _ in range(3))

    def encode(self, samples):
        return self.inputs


class V2CTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.sequences = [padded([torch.randn(n, 128), torch.randn(5, 128)]) for n in (2, 3, 4)]
        self.model = ProjectedModel(V2CPath, self.sequences)
        self.samples = [dict(sample_id=str(i), label=i * 0.3) for i in range(2)]

    def test_masks_and_gradients(self):
        path = self.model.paths[0].eval()
        expected = path(self.sequences[0], self.sequences[1:])
        for values, valid in self.sequences:
            values[~valid] = 1000
        actual = path(self.sequences[0], self.sequences[1:])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        for block in path.bottlenecks:
            self.assertEqual(block[0].weight.shape, (32, 128))
            self.assertEqual(block[2].weight.shape, (128, 32))
            for parameter in block.parameters():
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum(), 0)

    def test_keep_masks_and_zero_primary(self):
        path = self.model.paths[0]
        primary, valid = self.sequences[0]
        query = primary * 1e-12
        contexts = [torch.ones_like(query), -torch.ones_like(query)]
        main, aux = path.merge(query, contexts, valid, torch.tensor([[False, False], [True, False]]))
        self.assertTrue(torch.isfinite(main).all())
        self.assertTrue((main[~valid] == 0).all())
        self.assertTrue((aux[0] == 0).all())
        torch.testing.assert_close(aux[1], masked_rms_norm(contexts[0], valid)[1] * 0.25)
        with patch("torch.rand", return_value=torch.zeros(2, 2)):
            path.head.eval()
            a = path((query, valid), self.sequences[1:])
            b = path((query, valid), self.sequences[1:][::-1])
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        primary.zero_()
        _, effects, norms = measure(self.model.eval(), self.samples)
        report = summarize(effects, norms)
        self.assertEqual(report["zero_primary_count"], [2, 0, 0])
        self.assertIsNone(report["mean_rms"]["rho"][0])

    def test_interventions(self):
        values, valid = self.sequences[0]
        changed = perturb(values, valid, ["0", "1"], 0)
        self.assertTrue(torch.equal(changed[~valid], values[~valid]))
        for i in range(2):
            torch.testing.assert_close((changed[i] - values[i]).norm(), values[i, valid[i]].norm())
        torch.testing.assert_close(changed.flip(0), perturb(values.flip(0), valid.flip(0), ["1", "0"], 0))
        with self.assertRaises(ValueError):
            measure(self.model, self.samples)
        for model in (self.model, ProjectedModel(DominantPath, self.sequences)):
            baseline, effects, norms = measure(model.eval(), self.samples)
            self.assertEqual(effects.shape, (2, 2, 3, 3, 2))
            self.assertTrue(torch.equal(effects, measure(model, self.samples)[1]))
            masked = [(torch.zeros_like(values), valid), *self.sequences[1:]]
            prediction = model.predict_projected(masked)
            torch.testing.assert_close(effects[:, 0, :, 0, 0], (prediction - baseline).abs())
            torch.testing.assert_close(effects[0, 0, :, 0, 1], prediction[0].abs() - baseline[0].abs())
            report = summarize(effects, norms)
            self.assertEqual("mean_rms" in report, model is self.model)
