"""Check the recorded physical outcomes without needing mesh downloads in CI."""

import json
import unittest
from pathlib import Path

import numpy as np


class RetryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(
            (Path(__file__).resolve().parents[1] / "sort_results.json").read_text()
        )

    def test_force_comparison(self):
        base, tuned = self.data["baseline"], self.data["relief"]
        self.assertEqual(len(base), 32)
        self.assertEqual(
            [(r["seed"], r["dx"]) for r in base], [(r["seed"], r["dx"]) for r in tuned]
        )
        self.assertLess(
            np.mean([r["full_peak"] for r in tuned]), np.mean([r["full_peak"] for r in base])
        )
        for row in base + tuned:
            self.assertTrue(75 <= abs(row["dx"]) <= 100)
            if row["success"]:
                self.assertTrue(row["standing"] and row["placed"] and row["released"])
                self.assertGreater(row["margin"], 0)
                self.assertLess(row["full_peak"], 10)
                self.assertGreaterEqual(row["held"], 200)

    def test_sort(self):
        cases = self.data["complete"]
        self.assertTrue(any(r["success"] for r in cases))
        self.assertTrue(any(not r["success"] for r in cases))
        for r in cases:
            if r["success"]:
                self.assertGreater(r["walk_m"], 0.5)
                self.assertEqual(r["placed"], [True, True])
                self.assertGreater(min(r["clearance_mm"]), 0)
                self.assertLess(np.max(r["peak_N"]), 10)
                retry = r["retry"]
                self.assertGreater(retry["drop_mm"], 20)
                self.assertTrue(25 <= abs(retry["travel_mm"]) <= 100)
                self.assertGreaterEqual(retry["rolling_ms"], 50)
                self.assertGreaterEqual(retry["held"], 200)
                self.assertGreater(retry["lift"], 75)
