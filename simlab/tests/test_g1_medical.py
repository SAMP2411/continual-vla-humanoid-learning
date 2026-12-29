"""Audit recorded trials everywhere and physical geometry with local assets."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))


class MedicalTests(unittest.TestCase):
    def test_recorded_sweep(self):
        rows = json.loads((LAB / "medical_results.json").read_text())
        self.assertEqual([r["shift_mm"] for r in rows], [0, -3, 3, -6, 6, 0])
        for r in rows[:-1]:
            self.assertTrue(r["success"])
            self.assertGreater(r["assist_nm"], 0)
            self.assertEqual(r["steps"], ["left", "right"] * 3 + ["left"])
            self.assertGreater(r["forward_m"], 0.48)
            self.assertEqual(set(r["items"]), {"gauze", "dressing"})
            for item in r["items"].values():
                self.assertTrue(item["success"] and item["released"] and item["on_floor"])
                self.assertGreaterEqual(item["grip_samples"], 20)
                self.assertGreater(item["lift_mm"], 50)
                self.assertGreater(item["wall_mm"], 0)
        self.assertEqual(rows[-1]["assist_nm"], 0)
        self.assertFalse(rows[-1]["success"])

    @unittest.skipUnless(
        (LAB / "runs/medical/L_hand_base_link.STL").is_file()
        and (LAB / "runs/unitree_g1/g1_with_hands.xml").is_file(),
        "local G1 assets",
    )
    def test_free_packages_and_inner_dimensions(self):
        import g1_medical as lab

        model = lab.build()
        self.assertEqual(model.neq, 0)
        for name in lab.ITEMS:
            joint = model.body(name).jntadr[0]
            self.assertEqual(model.jnt_type[joint], lab.mj.mjtJoint.mjJNT_FREE)
        bottom = model.geom("tray2")
        floor = bottom.pos[2] + bottom.size[2]
        for axis, kind in enumerate(("end", "side")):
            lo = model.geom(kind + "2-1")
            hi = model.geom(kind + "21")
            self.assertAlmostEqual(
                hi.pos[axis] - hi.size[axis] - lo.pos[axis] - lo.size[axis], 0.15
            )
            for wall in (lo, hi):
                self.assertAlmostEqual(wall.pos[2] + wall.size[2] - floor, 0.05)
                self.assertGreater(wall.rgba[1], max(wall.rgba[0], wall.rgba[2]))
        np.testing.assert_allclose(2 * lab.HALF, [0.048, 0.094, 0.04])
