import io
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rolling import Roll  # noqa: E402


class DirectTests(unittest.TestCase):
    def test_alignment(self):
        with zipfile.ZipFile(ROOT / "direct.zip") as z:
            for seed in range(6400, 6410):
                rows = np.load(io.BytesIO(z.read(f"{seed}/rows.npy")))
                self.assertEqual(rows.shape, (300, 30))
                self.assertTrue(np.isfinite(rows).all())
                for a, seq in enumerate(rows.reshape(2, 150, 30)):
                    self.assertTrue((seq[:, 0] == a).all())
                    np.testing.assert_array_equal(seq[:, 1], np.arange(800, 1550, 5))
                    for tick in range(800, 1550, 100):
                        im = Image.open(io.BytesIO(z.read(f"{seed}/{a}_{tick}.jpg")))
                        self.assertEqual(im.size, (320, 240))
                        im.verify()

    def test_rolling_requires_contact_and_rotation(self):
        trial = Roll(0.2)
        trial.track = [
            [1350, 0, 0, 0, 20, 0.2, True],
            [1355, 0.002, 0, 0, 20, 0.2, False],
            [1360, 0.004, 0, 0, 0, 0.2, True],
            [1365, 0.006, 0, 0, 20, 0.2, True],
        ]
        self.assertEqual(trial.metrics()["rolling_ms"], 10)
