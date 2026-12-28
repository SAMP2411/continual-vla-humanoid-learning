import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "install physics.txt")
class ImitationTests(unittest.TestCase):
    def test_rollouts_and_reload(self):
        import imitate as job

        self.assertTrue(set(job.TRAIN).isdisjoint(job.TEST))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "trial"
            report = job.train(root)
            demos = json.loads((root / "demos.json").read_text())
            self.assertEqual([x for x, _ in demos], list(job.TRAIN))
            self.assertLess(report["losses"][-1][1], report["losses"][0][1])
            self.assertGreaterEqual(report["learned"]["accurate"], 10)
            self.assertLess(report["learned"]["mae_m"], report["fixed"]["mae_m"])
            self.assertTrue(report["learned"]["rows"][-1]["accurate"])
            policy = json.loads((root / "policy.json").read_text())
            self.assertEqual(policy, job.fit(demos)[0])
            with self.assertRaises(ValueError):
                job.predict(policy, 0.5)
            if importlib.util.find_spec("mlflow"):
                uri = f"sqlite:///file:{root.parent.name}?mode=memory&cache=shared&uri=true"
                for _ in range(2):
                    job.track(root, report, "retry", uri, (root.parent / "files").as_uri())
                client = job.get_client(uri)
                exp = client.get_experiment_by_name("simlab-imitation")
                (row,) = client.search_runs([exp.experiment_id])
                self.assertEqual(
                    row.data.metrics["learned_accurate"], report["learned"]["accurate"]
                )
                self.assertIn(
                    "policy.json", {a.path for a in client.list_artifacts(row.info.run_id)}
                )
