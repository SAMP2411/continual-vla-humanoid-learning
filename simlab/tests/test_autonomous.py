import json
import sys
import tempfile
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from audit_auto import validate  # noqa: E402
from auto_sort import Loss  # noqa: E402
from local_lab import trials  # noqa: E402


class TestAutonomous(unittest.TestCase):
    def test_loss_requires_grasp_and_persistent_loss(self):
        monitor = Loss()
        for _ in range(10):
            self.assertFalse(monitor.update(True, [0, 0]))
        for _ in range(4):
            self.assertFalse(monitor.update(True, [0.5, 1.0]))
        for force in [0, 0, 0.4, 0, 0]:
            self.assertFalse(monitor.update(True, [force, 1.0]))
        self.assertTrue(monitor.update(True, [0, 1.0]))

    def test_release_resets(self):
        monitor = Loss()
        for _ in range(6):
            monitor.update(True, [1, 1])
        self.assertFalse(monitor.update(False, [0, 0]))
        for _ in range(5):
            self.assertFalse(monitor.update(True, [1, 0]))

    def test_incomplete_dashboard_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runs").mkdir()
            (root / "runs/auto_a.jsonl").write_text('{"seed":1000}\n{"seed":')
            self.assertEqual(trials(root), [{"seed": 1000}])

    def test_evidence(self):
        data = json.loads((LAB / "autonomous.json").read_text())
        audit = json.loads((LAB / "desktop/audit.json").read_text())
        self.assertEqual(validate(data, audit["late"]), audit["summary"])
        self.assertEqual([r["seed"] for r in data], list(range(1000, 1200)))
        self.assertEqual(sum(r["injected_tick"] is None for r in data), 40)
        for r in data:
            if r["success"]:
                self.assertEqual(r["placed"], [True, True])
                self.assertGreater(min(r["clearance_mm"]), 0)
                self.assertGreater(r["walk_m"], 0.5)
                self.assertLessEqual(max(map(max, r["peak_N"])), 10)
                if r["slip"]:
                    self.assertIsNotNone(r["alarm"])
                    self.assertGreaterEqual(r["retry"]["held"], 200)
                    self.assertGreater(r["retry"]["lift"], 75)
