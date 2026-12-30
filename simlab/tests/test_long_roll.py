import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class LongRollTest(unittest.TestCase):
    def test_examples(self):
        with np.load(ROOT / "roll_teacher.npz") as data:
            trajectories = data["examples"]
            self.assertEqual(trajectories.shape, (68, 165, 22))
            self.assertTrue(np.isfinite(trajectories).all())

    def test_report(self):
        report = json.loads((ROOT / "reach_summary.json").read_text())
        for name, expected in (("paired", 226), ("fresh", 217)):
            group = report[name]
            self.assertEqual(sum(group["n"][:3]), 120)
            self.assertEqual(sum(group["n"][3:]), 120)
            self.assertEqual(sum(group["hybrid"]), expected)
            self.assertTrue(np.all(np.array(group["hybrid"]) <= group["n"]))
        matched = report["paired"]
        gain = sum(matched["hybrid"]) - sum(matched["direct"])
        self.assertEqual(gain, matched["rescued"] - matched["regressed"])

    def test_notebook_syntax(self):
        notebook = json.loads((ROOT / "Reach-Kaggle.ipynb").read_text())
        self.assertEqual(len(notebook["cells"]), 3)
        for cell in notebook["cells"]:
            compile("".join(cell["source"]), cell["id"], "exec")
