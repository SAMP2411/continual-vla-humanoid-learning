"""Track the fixed-foot MuJoCo experiment independently of arm promotion."""
import argparse
import os
import tempfile
from pathlib import Path

import balance
from mlops import exp_id, get_client, log_once, validate_id
from ops import sha

EXPERIMENT = "simlab-ankle-balance"


def run(workflow, uri, artifact_location=None):
    validate_id(workflow)
    client = get_client(uri)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "balance"
        balance.train(root)
        report = balance.verify(root)
        experiment = exp_id(client, artifact_location, name=EXPERIMENT)
        source = sha(root / "metrics.json")
        common = dict(source_sha256=source, mujoco=report["mujoco"],
                      xml_sha256=report["xml"], controller_sha256=report["source"])
        for trial in report["trials"]:
            kp, kd = trial["gains"]
            log_once(client, experiment, workflow, f"kp-{kp}-kd-{kd}",
                     dict(common, kp=kp, kd=kd, split="train"),
                     [("train_recovered", trial["recovered"], 0),
                      ("train_loss", trial["loss"], 0)], [])
        kp, kd = report["gains"]
        return log_once(
            client, experiment, workflow, "balance-verification",
            dict(common, kp=kp, kd=kd, split="holdout", cases=len(balance.HOLDOUT)),
            [("holdout_recovered", report["holdout"]["recovered"], 0),
             ("baseline_recovered", report["baseline"]["recovered"], 0),
             ("holdout_loss", report["holdout"]["loss"], 0)],
            [root / "metrics.json", root / "release.json", balance.XML, Path(balance.__file__)],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    args = parser.parse_args()
    print("Balance verification run", run(args.workflow, args.tracking_uri))
