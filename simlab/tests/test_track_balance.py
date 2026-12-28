import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("mujoco", "mlflow")),
                     "install physics.txt and mlops/requirements.txt")
class BalanceTrackingTests(unittest.TestCase):
    def test_isolated_replay_and_evidence(self):
        import track_balance as job
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uri = f"sqlite:///file:{root.name}?mode=memory&cache=shared&uri=true"
            location = (root / "files").as_uri()
            with self.assertRaisesRegex(ValueError, "mandatory"):
                job.run("test", None)
            verification = job.run("test", uri, location)
            self.assertEqual(job.run("test", uri, location), verification)
            client = job.get_client(uri)
            exp = client.get_experiment_by_name(job.EXPERIMENT)
            rows = client.search_runs([exp.experiment_id])
            self.assertEqual(len(rows), 13)
            self.assertTrue(all(r.info.status == "FINISHED" for r in rows))
            self.assertTrue(all(r.data.tags["workflow_id"] == "test" for r in rows))
            self.assertIsNone(client.get_experiment_by_name("simlab-continual-learning"))
            result = client.get_run(verification).data
            self.assertEqual(result.metrics["holdout_recovered"], 4)
            self.assertEqual(result.metrics["baseline_recovered"], 0)
            self.assertEqual({a.path for a in client.list_artifacts(verification)},
                             {"metrics.json", "release.json", "balance.xml", "balance.py"})
