import unittest
from pathlib import Path

import yaml


class WorkflowTests(unittest.TestCase):
    def test_humanoid_job(self):
        lab = Path(__file__).resolve().parents[1]
        spec = yaml.safe_load((lab / "mlops/workflow.yaml").read_text())["spec"]
        templates = {t["name"]: t for t in spec["templates"]}
        tasks = {t["name"]: t for t in templates[spec["entrypoint"]]["dag"]["tasks"]}
        job = tasks["verify-humanoid"]
        self.assertEqual(job["dependencies"], ["verify-balance"])
        container = templates[job["template"]]["container"]
        self.assertEqual(container["command"], ["python", "simlab/track_humanoid.py"])
        self.assertEqual(container["args"], ["--workflow", "{{workflow.uid}}"])
        dockerfile = (lab / "mlops/Dockerfile").read_text()
        for filename in ["standing.py", "standing.xml", "push.py", "track_humanoid.py"]:
            self.assertIn("simlab/" + filename, dockerfile)
            self.assertTrue((lab / filename).is_file())
        clone = tasks["clone-shoulder"]
        self.assertEqual(clone["dependencies"], ["verify-humanoid"])
        command = templates[clone["template"]]["container"]["command"]
        self.assertEqual(command, ["python", "simlab/imitate.py"])
        self.assertIn(command[1], dockerfile)
        workflow = lab.parent / ".github/workflows/mlops-argo.yml"
        steps = yaml.safe_load(workflow.read_text())["jobs"]["end-to-end"]["steps"]
        checks = next(s["run"] for s in steps if "simlab-humanoid" in s.get("run", ""))
        self.assertIn('metrics["push_successes"] == 4', checks)
