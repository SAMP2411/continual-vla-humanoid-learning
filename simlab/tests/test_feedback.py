import importlib.util
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and importlib.util.find_spec("PIL"),
    "requires physics and camera",
)
class FeedbackTests(unittest.TestCase):
    def test_commands(self):
        import language

        for word, value in (("six", 6), ("ten", 10), ("fourteen", 14)):
            self.assertEqual(
                language.parse(f"Please slide the orange slider by {word} centimeters."),
                value / 100,
            )
        for text in (
            "push orange block 20 cm",
            "push blue block 6 cm",
            "stop",
            "do not push orange block 6 cm",
        ):
            with self.assertRaises(ValueError):
                language.parse(text)

    def test_gate(self):
        from monitor import audit

        valid = dict(
            normal_closed_hits=12,
            offset_closed_hits=12,
            monitored_hits=11,
            monitored_mae_cm=0.3,
            position_mae_m=0.001,
            walks=6,
            min_steps=15,
            min_m=3.0,
        )
        self.assertFalse(audit(valid))
        self.assertEqual(audit(dict(valid, position_mae_m=0.02, walks=4)), ["calibration", "gait"])

    def test_idle_cannot_walk(self):
        import gait

        model = gait.mj.MjModel.from_xml_path(str(gait.XML))
        row = gait.rollout(model, [0.0] * 8, seconds=1.0)
        self.assertEqual(row["steps"], 0)
        self.assertLess(abs(row["distance"]), 0.01)

    @unittest.skipUnless(os.getenv("SIMLAB_RENDER") == "1", "needs camera")
    def test_repeated_observations(self):
        import language as lab
        from perception import capture, centroid, scene

        model = lab.mj.MjModel.from_xml_string(scene())
        with lab.mj.Renderer(model, 240, 320) as renderer:
            x = [centroid(capture(model, renderer, s)) for s in (0.19, 0.43)]
            cal = lab.np.polyfit(x, [0.19, 0.43], 1)
            rows = [
                lab.episode(
                    model,
                    renderer,
                    cal,
                    None,
                    0.28,
                    "push orange block 10 cm",
                    f,
                    0.1,
                    planner=lambda x, t: 0.59,
                )
                for f in (False, True)
            ]
        self.assertFalse(rows[0]["success"])
        self.assertTrue(rows[1]["success"])
        self.assertEqual(len(rows[1]["visual_trace"]), 40)
        self.assertGreater(rows[1]["final_angle"], rows[0]["final_angle"])
