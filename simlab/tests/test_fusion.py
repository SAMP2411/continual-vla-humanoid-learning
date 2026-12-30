"""Check bounded pressure recovery independently of model weights."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion import Hybrid  # noqa: E402


def reading(thumb, index):
    levels = {"thumb": thumb, "index": index}
    return SimpleNamespace(sensor=lambda name: SimpleNamespace(data=[levels[name]]))


class FusionTest(unittest.TestCase):
    def test_both_pads_required_and_one_retry_per_item(self):
        agent = Hybrid(None, None)
        self.assertFalse(agent.missed(0, reading(1, 0.1)))
        self.assertTrue(agent.missed(0, reading(1, 0)))
        self.assertFalse(agent.missed(0, reading(1, 1)))
        with self.assertRaises(RuntimeError):
            agent.missed(0, reading(0, 0))
        self.assertTrue(agent.missed(1, reading(0, 1)))

    def test_abort_control(self):
        with self.assertRaises(RuntimeError):
            Hybrid(None, None, retry=False).missed(0, reading(0, 0))

    def test_new_context_on_retry(self):
        agent = Hybrid(lambda a, tick, r, d: 2 if tick == 800 else 1, None)
        self.assertEqual(agent.decide(1, 800, None, None), 2)
        self.assertEqual(agent.decide(1, 875, None, None), 1)
        self.assertEqual(agent.choice, 1)
