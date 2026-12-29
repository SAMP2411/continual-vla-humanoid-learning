"""Audit pinch results and the two physical contact surfaces."""

import json
import sys
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))


class PinchTests(unittest.TestCase):
    def test_trial_evidence(self):
        *trials, control = json.loads((LAB / "pinch_results.json").read_text())
        self.assertEqual([t["dx_mm"] for t in trials], [0, -6, 6])
        for t in trials:
            self.assertTrue(t["success"])
            self.assertEqual(t["placed"], [True, True])
            self.assertGreater(min(t["clearance_mm"]), 0)
            self.assertGreater(min(t["lift_mm"]), 80)
            self.assertGreater(min(t["two_pad_ms"]), 1000)
            self.assertGreater(t["sag_mm"], 5)
            self.assertLess(max(t["pose_error_mm"]), 6)
        self.assertEqual(control["curl"], 0)
        self.assertEqual(control["placed"], [False, False])
        self.assertLess(max(control["lift_mm"]), 1)

    @unittest.skipUnless(
        (LAB / "runs/medical/L_hand_base_link.STL").is_file()
        and (LAB / "runs/unitree_g1/g1_with_hands.xml").is_file(),
        "local G1 assets",
    )
    def test_pinch_geometry(self):
        import g1_pinch as lab

        m = lab.scene()
        self.assertEqual(m.neq, 0)
        for n in lab.NAMES:
            self.assertEqual(m.jnt_type[m.body(n).jntadr[0]], lab.mj.mjtJoint.mjJNT_FREE)
        for g, b in [("thumb", "R_thumb_distal"), ("index", "R_index_intermediate")]:
            self.assertEqual(m.geom(g).bodyid[0], m.body(b).id)
        for s in (-1, 1):
            for i in range(4):
                b = m.body(f"flex{s}_{i}")
                self.assertEqual(m.jnt_type[b.jntadr[0]], lab.mj.mjtJoint.mjJNT_BALL)
                self.assertEqual(b.rootid[0], m.body("catheter").id)
