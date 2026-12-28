import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard
from lab import train
from ops import promote


class DashboardTests(unittest.TestCase):
    def test_artifacts_comparison_incomplete_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for strategy in ("sequential", "replay"):
                train(root / strategy, strategy, 7, 2, 64, "numpy")
            train(root / "interrupted", "replay", 21, 2, 64, "numpy", interrupt_after=1)
            promote(root / "replay", root / "registry", minimum=0, max_forgetting=1)
            records = dashboard.collect([root, root / "replay"])
            self.assertEqual(len(records), 4)
            self.assertEqual(sum(r["status"] == "complete" for r in records), 3)
            self.assertEqual(sum(r["status"] == "incomplete" for r in records), 1)
            self.assertEqual(dashboard.groups(records)[0][1], [7])
            out = root / "report.html"
            dashboard.report(records, out)
            page = out.read_text(encoding="utf-8")
            self.assertIn("Matched-seed comparison", page)
            self.assertIn("Task retention matrix", page)
            self.assertIn("Checkpoint checksum matched", page)
            shutil.copytree(root / "replay", root / "duplicate")
            self.assertEqual(dashboard.groups(dashboard.collect([root])), [])
            (root / "sequential" / "COMPLETE").write_text("wrong")
            records = dashboard.collect([root])
            self.assertEqual(sum(r["status"] == "invalid" for r in records), 1)

    def test_reject_inconsistent_metrics_and_bad_release(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = root / "run"
            train(run, "replay", 1, 1, 32, "numpy")
            promote(run, root / "registry", minimum=0, max_forgetting=1)
            mpath = run / "metrics.json"
            m = json.loads(mpath.read_text())
            m["final_success"] = 2
            mpath.write_text(json.dumps(m))
            key = json.loads((root / "registry" / "active.json").read_text())["model"]
            (root / "registry" / key / "checkpoint.npz").write_bytes(b"corrupt")
            records = dashboard.collect([root])
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["status"] == "invalid" for r in records))

    def test_balance_checksum_and_safe_html(self):
        # Synthetic artifact fixture only; this does not execute MuJoCo.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = root / "balance"
            run.mkdir()
            m = {"holdout":{"recovered":4,"loss":.01},
                 "baseline":{"recovered":0,"loss":100},"gains":[800,200]}
            path = run / "metrics.json"
            path.write_text(json.dumps(m))
            (run / "release.json").write_text(json.dumps({"metrics":dashboard.sha(path)}))
            rows = dashboard.collect([root])
            self.assertEqual(rows[0]["status"], "complete")
            rows[0]["label"] = "<script>alert(1)</script>"
            out = root / "report.html"
            dashboard.report(rows, out)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", out.read_text())
            self.assertNotIn("<script>alert(1)</script>", out.read_text())
            path.write_text("{}")
            self.assertEqual(dashboard.collect([root])[0]["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
