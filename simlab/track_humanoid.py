"""Persist the standing and manipulation evidence under one workflow ID."""

import argparse
import os
import tempfile
from pathlib import Path

import push
import standing
from lab import atomic_json
from mlops import exp_id, get_client, log_once, validate_id
from ops import sha

EXPERIMENT = "simlab-humanoid"


def run(workflow, uri, location=None):
    validate_id(workflow)
    client = get_client(uri)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        counts = standing.run(root / "standing")
        standing.run(root / "standing", verify=True)
        xml = push.scene()
        scene = root / "push.xml"
        scene.write_text(xml, encoding="utf-8")
        trials = push.evaluate(xml)
        evidence = root / "push.json"
        atomic_json(
            evidence,
            dict(
                trials=trials,
                scene=sha(scene),
                controller=sha(Path(push.__file__)),
                standing=sha(root / "standing/metrics.json"),
                tracker=sha(Path(__file__)),
            ),
        )
        n = sum(row["success"] for row in trials["push"])
        idle = max(abs(row["distance_m"]) for row in trials["idle"])
        passed = n == len(push.STARTS) and idle < 0.001
        metrics = [
            ("standing_recovered", counts["controlled"], 0),
            ("passive_recovered", counts["passive"], 0),
            ("push_successes", n, 0),
            ("idle_drift_m", idle, 0),
            ("passed", int(passed), 0),
        ]
        metrics.extend(
            ("displacement_m", row["distance_m"], i) for i, row in enumerate(trials["push"])
        )
        run_id = log_once(
            client,
            exp_id(client, location, name=EXPERIMENT),
            workflow,
            "standing-and-push",
            dict(
                source_sha256=sha(evidence),
                mujoco=standing.mj.__version__,
                cases=len(push.STARTS),
                controller="scripted shoulder ramp",
            ),
            metrics,
            [
                scene,
                evidence,
                standing.XML,
                Path(standing.__file__),
                Path(push.__file__),
                Path(__file__),
                root / "standing/metrics.json",
                root / "standing/release.json",
            ],
        )
        if not passed:
            raise ValueError(f"Push gate failed, see MLflow run {run_id}")
        return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    if args.local:
        store = args.local.resolve()
        store.mkdir(parents=True, exist_ok=True)
        print(
            run(
                args.workflow,
                f"sqlite:///{(store / 'tracking.db').as_posix()}",
                (store / "artifacts").as_uri(),
            )
        )
    else:
        print(run(args.workflow, args.tracking_uri))
