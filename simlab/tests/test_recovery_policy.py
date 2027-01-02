import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from recovery_pack import delivered  # noqa: E402
from recovery_policy import PROMPTS, Policy, checksum, features  # noqa: E402
from recovery_report import compare  # noqa: E402


class PolicyTest(unittest.TestCase):
    def load(self, weights, digest=None):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "policy.json"
            p.write_text(json.dumps(dict(weights=weights, sha=digest or checksum(weights))))
            return Policy(p)

    def test_reject_corrupt(self):
        with self.assertRaises(ValueError):
            self.load([0] * 17, "corrupted")

    def test_placement_is_item_specific(self):
        row = dict(placed=[True, False], peak_N=[[4, 5], [0.2, 0.3]])
        self.assertTrue(delivered(row, dict(stem="5001_0", recovered=True)))
        self.assertFalse(delivered(row, dict(stem="5001_1", recovered=True)))
        self.assertFalse(delivered({}, dict(stem="5001_0", recovered=True)))

    def test_paired_results(self):
        pairs = json.loads((LAB / "desktop/paired.json").read_text())
        baseline = [p["baseline"] for p in pairs]
        student = [p["student"] for p in pairs]
        self.assertEqual(compare(baseline, student), pairs)
        self.assertEqual([r["seed"] for r in student], list(range(6000, 6020)))
        self.assertEqual(len({tuple(r["catheter_mm"]) for r in student}), 20)
        traces = [t for r in student for t in r["traces"]]
        self.assertTrue(any(t["max_grip_change"] > 0 for t in traces))
        self.assertTrue(any(t["shift_mm"] != 0 for t in traces))
        for t in traces:
            self.assertLessEqual(abs(t["shift_mm"]), 0.75)
            self.assertLessEqual(t["max_grip_change"], 0.012)
            self.assertEqual(t["steps"], 165)
        with self.assertRaises(ValueError):
            compare(baseline, student[::-1])

    def test_student_on_training_frame(self):
        policy = Policy(LAB / "student.json")
        with zipfile.ZipFile(LAB / "recovery_data.zip") as z:
            traces = json.loads(z.read("traces.json"))
            self.assertEqual({t["delivered"] for t in traces}, {True, False})
            for t in traces:
                self.assertIn(t["seed"], range(5000, 5040))
                self.assertEqual(len(t["samples"]), 165)
                with z.open(t["stem"] + ".jpg") as frame:
                    image = Image.open(frame).convert("RGB")
                shift = policy.aim(t["prompt"], t["x_mm"], image)
                self.assertLessEqual(abs(shift), 0.75)

    def test_inputs(self):
        base = features(PROMPTS[0], 0, 0, 0, [0, 0])
        for args in [
            (PROMPTS[1], 0, 0, 0, [0, 0]),
            (PROMPTS[0], 7, 0, 0, [0, 0]),
            (PROMPTS[0], 0, 1, 0, [0, 0]),
            (PROMPTS[0], 0, 0, 1, [0, 0]),
            (PROMPTS[0], 0, 0, 0, [0, 4]),
        ]:
            self.assertNotEqual(base, features(*args))

    def test_bounded_actions(self):
        policy = self.load([0.3] + [0] * 16)
        image = Image.new("RGB", (160, 120))
        for prompt in PROMPTS:
            self.assertLessEqual(abs(policy.aim(prompt, 35, image)), 0.75)
            self.assertEqual(policy.grip(prompt, 35, 0, [0, 0]), 0)
            self.assertLess(policy.grip(prompt, 35, 1, [6, 2]), policy.grip(prompt, 35, 1, [0, 0]))
            for force in [0, 2, 10, 100]:
                action = policy.grip(prompt, 35, 0.5, [force, force])
                self.assertLessEqual(abs(action - 0.5), 0.012)
        with self.assertRaises(ValueError):
            policy.aim("unsupported object", 0, image)
