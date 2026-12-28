import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "install physics.txt")
class PushTests(unittest.TestCase):
    def test_motion_requires_contact(self):
        import push

        report = push.evaluate(push.scene())
        self.assertEqual(len(report["push"]), 4)
        for idle, active in zip(report["idle"], report["push"], strict=True):
            self.assertEqual(idle["start_m"], active["start_m"])
            self.assertFalse(idle["contact"])
            self.assertAlmostEqual(idle["distance_m"], 0)
            self.assertTrue(active["success"])
            self.assertTrue(active["contact"] and active["upright"])
            self.assertGreaterEqual(active["distance_m"], 0.08)

    def test_contact_alone_is_insufficient(self):
        import push

        model = push.mj.MjModel.from_xml_string(push.scene())
        result = push.trial(model, 0.42, 0.85)
        self.assertTrue(result["contact"] and result["upright"])
        self.assertLess(result["distance_m"], 0.08)
        self.assertFalse(result["success"])

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "install mlops requirements")
    def test_retry(self):
        import track_humanoid as job

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            uri = f"sqlite:///file:{root.name}?mode=memory&cache=shared&uri=true"
            location = (root / "files").as_uri()
            first = job.run("test", uri, location)
            self.assertEqual(job.run("test", uri, location), first)
            client = job.get_client(uri)
            experiment = client.get_experiment_by_name(job.EXPERIMENT)
            row, = client.search_runs([experiment.experiment_id])
            self.assertEqual(row.info.status, "FINISHED")
            self.assertEqual(row.data.metrics["passed"], 1)
            self.assertEqual(len(client.get_metric_history(first, "displacement_m")), 4)
            artifacts = {a.path for a in client.list_artifacts(first)}
            self.assertTrue({"push.xml", "push.json", "metrics.json"} <= artifacts)
