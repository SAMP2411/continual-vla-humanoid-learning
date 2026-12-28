import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlops


class MLOpsTests(unittest.TestCase):
    def test_completed_run_reuse_and_required_tracking(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            mlops.train_one(root,"replay",7,1,32,"numpy")
            mlops.train_one(root,"replay",7,1,32,"numpy")
            with self.assertRaises(ValueError):
                mlops.train_one(root,"replay",7,2,32,"numpy")
            with self.assertRaises((ValueError,FileNotFoundError)):
                mlops.completed_runs(root)
            with self.assertRaisesRegex(ValueError,"mandatory"):
                mlops.get_client(None)

    @unittest.skipUnless(importlib.util.find_spec("mlflow"),"install mlops/requirements.txt")
    def test_real_tracking_idempotency(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            uri=f"sqlite:///file:{root.name}?mode=memory&cache=shared&uri=true"
            client=mlops.get_client(uri)
            experiment=mlops.exp_id(client,(root/"artifacts").as_uri())
            f=root/"evidence.txt"
            f.write_text("test result")
            params={"source_sha256":"test-source"}
            a=mlops.log_once(client,experiment,"test-workflow","test-run",params,[("loss",.2,1)],[f])
            b=mlops.log_once(client,experiment,"test-workflow","test-run",params,[("loss",.2,1)],[f])
            self.assertEqual(a,b)
            self.assertEqual(len(client.search_runs([experiment])),1)
            self.assertEqual(client.get_run(a).info.status,"FINISHED")
            self.assertEqual(client.get_run(a).data.metrics["loss"],.2)
            self.assertIn("evidence.txt",[x.path for x in client.list_artifacts(a)])
            with self.assertRaisesRegex(ValueError,"different artifacts"):
                mlops.log_once(client,experiment,"test-workflow","test-run",{"source_sha256":"changed"},[],[])


if __name__=="__main__":
    unittest.main()
