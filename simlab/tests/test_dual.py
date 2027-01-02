import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from auto_sort import Fault, Loss  # noqa: E402
from dual_report import validate  # noqa: E402
from rtx_check import candidate  # noqa: E402


class TwoItemTest(unittest.TestCase):
    def test_catheter_requires_both_pads_low(self):
        loss = Loss()
        for reading in [[0, 0]] * 5 + [[0.4, 0.4]] * 4 + [[0.01, 0.4]] * 6 + [[0, 0]] * 2:
            self.assertFalse(loss.update(True, reading, require_both=True))
        self.assertTrue(loss.update(True, [0, 0], require_both=True))
        self.assertFalse(loss.update(False, [0, 0], require_both=True))
        self.assertFalse(loss.armed)

    def test_friction_clock(self):
        rig = Fault(4003, item=1)
        rig.original = np.ones((2, 3))
        rig.deadline = 1.22
        model = SimpleNamespace(
            geom_friction=np.zeros((2, 3)),
            geom=lambda name: SimpleNamespace(id=int(name == "thumb")),
        )
        rig.advance(model, SimpleNamespace(time=1.218))
        self.assertFalse(model.geom_friction.any())
        rig.advance(model, SimpleNamespace(time=1.22))
        self.assertEqual(rig.duration_ms, 220)
        np.testing.assert_array_equal(model.geom_friction, rig.original)

    def test_vulkan_extensions_belong_to_one_device(self):
        info = "GPU0:\n deviceName = NVIDIA L40S\n VK_KHR_acceleration_structure\n"
        ray = " VK_KHR_ray_tracing_pipeline\n"
        self.assertIsNone(candidate(info + "GPU1:\n deviceName = software\n" + ray))
        self.assertEqual(candidate(info + ray), "NVIDIA L40S")

    def test_records(self):
        records = json.loads((LAB / "desktop/dual.json").read_text())
        validate(records)
        with self.assertRaises(ValueError):
            validate(records[:-1])
        for r in records:
            if r["success"]:
                self.assertGreater(min(r["clearance_mm"]), 0)
                self.assertLessEqual(max(map(max, r["peak_N"])), 10)
        next(r for r in records if r["success"] and r["item"] == "catheter")["slip"] = False
        with self.assertRaises(ValueError):
            validate(records)
