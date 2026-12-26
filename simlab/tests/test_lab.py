import json
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from lab import Arm, Model, camera, dataset, fk, ik, observation, scene, train
from ops import promote, rollback


class LabTests(unittest.TestCase):
    def test_kinematics_and_servo(self):
        q = np.array([.3,1.1])
        np.testing.assert_allclose(ik(fk(q)),q,atol=1e-6)
        a=Arm()
        for _ in range(60):
            point=a.step(q)
        np.testing.assert_allclose(point,fk(q),atol=1e-6)

    def test_camera_and_data(self):
        targets,_=scene(np.random.default_rng(42))
        for t in range(3):
            np.testing.assert_allclose(observation(camera(targets),t)[:2],targets[t],atol=.025)
        for a,b in zip(dataset(9,1,32),dataset(9,1,32)):
            np.testing.assert_array_equal(a,b)

    def test_resume_and_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"a",Path(d)/"b"
            args=("replay",7,3,64,"numpy")
            self.assertTrue(train(a,*args))
            self.assertFalse(train(b,*args,interrupt_after=4))
            self.assertFalse((b/"COMPLETE").exists())
            with self.assertRaises(ValueError):
                train(b,"sequential",7,3,64,"numpy",resume=True)
            self.assertTrue(train(b,*args,resume=True))
            m1,m2=Model(0),Model(0)
            m1.load(a/"checkpoint.npz")
            m2.load(b/"checkpoint.npz")
            for x,y in zip(m1.params,m2.params):
                np.testing.assert_array_equal(x,y)
            j1=json.loads((a/"metrics.json").read_text())
            j2=json.loads((b/"metrics.json").read_text())
            self.assertEqual(j1["history"],j2["history"])
            self.assertEqual(j1["dataset_sha256"],j2["dataset_sha256"])

    def test_release_gate_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            run,reg=Path(d)/"run",Path(d)/"reg"
            train(run,"replay",7,2,64,"numpy")
            with self.assertRaises(ValueError):
                promote(run,reg,minimum=1.1)
            self.assertFalse((reg/"active.json").exists())
            promote(run,reg,minimum=0.,max_forgetting=1.)
            key=json.loads((reg/"active.json").read_text())["model"]
            rollback(reg,key)
            self.assertEqual(json.loads((reg/"active.json").read_text())["model"],key)
            with self.assertRaises(ValueError):
                rollback(reg,"../bad")


if __name__=="__main__":
    unittest.main()
