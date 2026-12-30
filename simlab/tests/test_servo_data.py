"""Audit the archived tactile demonstrations without rendering."""

import unittest
from pathlib import Path

import numpy as np


class ServoDataTests(unittest.TestCase):
    def test_episode_split_and_contacts(self):
        with np.load(
            Path(__file__).resolve().parents[1] / "servo.npz", allow_pickle=False
        ) as archive:
            seeds = archive["seeds"]
            data = archive["data"]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertGreaterEqual(len(seeds), 200)
        self.assertEqual(data.shape, (len(seeds), 150, 55))
        self.assertTrue(np.isfinite(data).all())
        self.assertTrue((data[:, :, 0] == (seeds % 2)[:, None]).all())
        self.assertTrue((data[:, :, 27:29].max(axis=1) > 0).all())
        self.assertLess(float(abs(data[:, :, 42:]).max()), 0.006)
        for group in (seeds % 10 < 8, seeds % 10 >= 8):
            self.assertEqual(set(seeds[group] % 2), {0, 1})
