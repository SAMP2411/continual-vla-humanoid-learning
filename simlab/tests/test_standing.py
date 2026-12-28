import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "install physics.txt")
class StandingTests(unittest.TestCase):
    def test_release(self):
        import standing

        model = standing.mj.MjModel.from_xml_path(str(standing.XML))
        self.assertEqual((model.nv, model.nu), (13, 7))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "trial"
            self.assertEqual(standing.run(root), {"controlled": 8, "passive": 0})
            standing.run(root, verify=True)
            with self.assertRaises(FileExistsError):
                standing.run(root)
            (root / "metrics.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                standing.run(root, verify=True)

    def test_failure_retains_metrics_only(self):
        import standing

        report = {"controlled": [{"recovered": False}], "passive": []}
        with tempfile.TemporaryDirectory() as folder, patch.object(
            standing, "evaluate", return_value=report
        ):
            root = Path(folder) / "trial"
            with self.assertRaisesRegex(ValueError, "gate failed"):
                standing.run(root)
            self.assertTrue((root / "metrics.json").exists())
            self.assertFalse((root / "release.json").exists())
