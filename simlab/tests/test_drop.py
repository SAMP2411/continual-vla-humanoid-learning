"""Audit drop evidence and the retry bound without rendering."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drop import Trial  # noqa: E402


class DropTests(unittest.TestCase):
    def test_require_physical_loss_relift_and_placement(self):
        trial = Trial(0)
        trial.shift = np.zeros(2)
        trial.logs[0] = [(1250, 800, True, 1), (1300, 755, False, 0)]
        self.assertFalse(trial.summary(dict(success=True))["recovered"])
        trial.logs[0].extend([(1100, 755, True, 1), (1400, 850, True, 1)])
        self.assertFalse(trial.summary(dict(success=False))["recovered"])
        self.assertTrue(trial.summary(dict(success=True))["recovered"])
        trial.logs[0][1] = (1300, 797, False, 0)
        self.assertFalse(trial.summary(dict(success=True))["recovered"])

    def test_bounded_pressure_retry(self):
        trial = Trial(None)
        trial.low = [4, 5]
        self.assertFalse(trial.retry(0, None))
        self.assertTrue(trial.retry(1, None))
        trial.low[1] = 5
        with self.assertRaises(RuntimeError):
            trial.retry(1, None)

    def test_release_needs_tracking_pressure_alignment_and_opt_in(self):
        from types import SimpleNamespace

        def state(x=0.0, force=0.2):
            return SimpleNamespace(
                geom=lambda name: SimpleNamespace(xpos=np.array([x, 0.0, 0.0])),
                sensor=lambda name: SimpleNamespace(data=[force if name == "index" else 0.3]),
            )

        dest = np.zeros(3)
        trial = Trial(None)
        self.assertFalse(trial.permit_release(1, state(), dest, 20))
        trial.guard = True
        for d, updates in [
            (state(), 10),
            (state(0.011), 20),
            (state(force=0.0), 20),
            (state(force=11.0), 20),
        ]:
            self.assertFalse(trial.permit_release(1, d, dest, updates))
        self.assertTrue(trial.permit_release(1, state(0.003), dest, 20))
        self.assertEqual(len(trial.overrides), 1)
