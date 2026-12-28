import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and importlib.util.find_spec("PIL"),
    "requires MuJoCo and Pillow",
)
class CameraTests(unittest.TestCase):
    def test_no_command_when_missing_or_ambiguous(self):
        import perception as p

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            p.command(frame, [0.002, 0], {})
        frame[10:30, 40:60] = [180, 90, 20]
        self.assertAlmostEqual(p.centroid(frame), 49.5)
        frame[10:30, 200:220] = [180, 90, 20]
        with self.assertRaises(ValueError):
            p.command(frame, [0.002, 0], {})

    @unittest.skipUnless(os.getenv("SIMLAB_RENDER") == "1", "requires OpenGL")
    def test_calibration_and_rollout(self):
        import perception as p

        model = p.mj.MjModel.from_xml_string(p.scene())
        demos = [(s, p.imitate.demonstrate(model, s)) for s in p.imitate.TRAIN]
        policy, _ = p.imitate.fit(demos)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "camera"
            report = p.evaluate(policy, root)
            self.assertEqual(len(list(root.glob("frame-*.png"))), 12)
            self.assertLess(report["metrics"]["position_mae_m"], 0.005)
            self.assertGreaterEqual(report["metrics"]["accurate"], 10)
            for row in report["rows"]:
                rgb = np.asarray(p.Image.open(root / f"frame-{round(row['start_m'] * 100)}.png"))
                _, _, angle = p.command(rgb, report["calibration"], policy)
                self.assertEqual(angle, row["angle"])
