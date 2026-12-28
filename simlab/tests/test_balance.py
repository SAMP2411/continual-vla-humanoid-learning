import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab


class PipelineTests(unittest.TestCase):
    def test_temporary_lock(self):
        with patch.object(lab.os, "name", "nt"), patch.object(
            lab.os, "replace", side_effect=[PermissionError(), None]
        ) as replace:
            lab.replace_file("temp", "dest")
            self.assertEqual(replace.call_count, 2)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "install physics.txt")
    def test_balance(self):
        import balance

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "trial"
            balance.train(root)
            report = balance.verify(root)
            self.assertEqual(report["baseline"]["recovered"], 0)
            self.assertEqual(report["holdout"]["recovered"], 4)
            with self.assertRaises(FileExistsError):
                balance.train(root)
            (root / "metrics.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                balance.verify(root)
