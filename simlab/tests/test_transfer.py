import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "safetensors", "mujoco", "PIL")),
    "install transfer dependencies",
)
class TransferTests(unittest.TestCase):
    def test_fit_and_reload(self):
        import smol_transfer as job

        t = job.torch
        x = t.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
        y = t.tensor([0.1, 0.9, 0.1])
        prior = t.zeros(3)
        row = job.update(x, y, prior)
        self.assertTrue(t.isfinite(row).all())
        self.assertLess(float((x @ row - y).abs().max()), 0.001)
        self.assertTrue(t.equal(prior, t.zeros_like(prior)))
        self.assertTrue(t.allclose(job.update(x, x @ row, row), row))
        from safetensors.torch import load, save

        reloaded = load(save({"row": row}))["row"]
        self.assertTrue(t.equal(row, reloaded))

    def test_disjoint_positions(self):
        import smol_transfer as job

        self.assertTrue(set(job.TRAIN).isdisjoint(job.TEST))
        self.assertEqual(len(job.TEST) * len(job.GOALS), 12)

    def test_never_silently_substitute_cpu(self):
        from unittest.mock import patch

        import smol_transfer as job

        with patch.object(job.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "No GPU"):
                job.run(None, None, "cuda")
