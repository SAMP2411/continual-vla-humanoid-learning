"""Audit the local release, replay walking and write MLflow evidence."""

import argparse
import json
from pathlib import Path

import gait
from lab import atomic_json
from mlops import exp_id, get_client, log_once, validate_id
from ops import sha


def audit(report):
    checks = {
        "feedback": min(report["normal_closed_hits"], report["offset_closed_hits"]) >= 10,
        "accuracy": report["monitored_hits"] >= 10 and report["monitored_mae_cm"] < 2,
        "calibration": report["position_mae_m"] < 0.005,
        "gait": report["walks"] == 6 and report["min_steps"] >= 10 and report["min_m"] >= 2,
    }
    return [k for k, v in checks.items() if not v]


def run(root, workflow):
    validate_id(workflow)
    camera = root / "camera" / "lesson-5"
    feedback = root / "language" / "feedback-2" / "results.json"
    adapted = root / "adapted"
    files = [
        root.parent / "gait-final.json",
        camera / "vision.json",
        feedback,
        adapted / "evaluation.json",
    ]
    walking, vision, commands, model = [json.loads(path.read_text()) for path in files]
    for name, digest in vision["hashes"].items():
        if not name.endswith(".py") and sha(camera / name) != digest:
            raise ValueError(f"Changed artifact {name}")
    robot = gait.mj.MjModel.from_xml_path(str(gait.XML))
    trials = [gait.rollout(robot, walking["policy"], 6, v) for v in walking["velocities"]]
    if trials != walking["results"]:
        raise ValueError("Gait replay mismatch")
    metrics = dict(
        commands["metrics"],
        **vision["metrics"],
        walks=sum(not row["fell"] for row in trials),
        min_steps=min(row.get("steps", 0) for row in trials),
        min_m=min(row.get("distance", 0) for row in trials),
    )
    for key, value in model.items():
        metrics[key + "_hits"] = value["hits"]
        metrics[key + "_mae_cm"] = value["mae_cm"]
    alerts = audit(metrics)
    files.extend(
        [
            adapted / "pretrained.json",
            adapted / "delta.json",
            gait.XML,
            *(
                Path(__file__).with_name(k + ".py")
                for k in ("gait", "language", "adapt", "monitor")
            ),
        ]
    )
    receipt = root / f"{workflow}-audit.json"
    report = dict(metrics=metrics, alerts=alerts, files={path.name: sha(path) for path in files})
    if receipt.exists() and json.loads(receipt.read_text()) != report:
        raise ValueError("Choose a fresh workflow ID")
    atomic_json(receipt, report)
    client = get_client(f"sqlite:///{(root / 'tracking.db').as_posix()}")
    exp = exp_id(client, (root / "artifacts").as_uri(), name="simlab-audit")
    run_id = log_once(
        client,
        exp,
        workflow,
        "simulation-release",
        dict(source_sha256=sha(receipt), status="blocked" if alerts else "passed"),
        [(k, v, 0) for k, v in metrics.items()]
        + [("reward", v, i) for i, v in enumerate(walking["history"])],
        [*files, receipt],
    )
    print(run_id, alerts)
    if alerts:
        raise ValueError("Simulation release blocked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workflow", required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.workflow)
