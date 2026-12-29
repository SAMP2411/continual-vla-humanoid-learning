"""Store the pretrained transfer comparison in the existing MLflow database."""

import argparse
import json
from pathlib import Path

from mlops import exp_id, get_client, log_once
from ops import sha


def track(folder, store, workflow):
    path = folder / "metrics.json"
    report = json.loads(path.read_text())
    row = folder / "shoulder.safetensors"
    metrics = {"delta_norm": report["delta_norm"]}
    for stage, group in report["results"].items():
        trials = group["trials"]
        if len(trials) != report["test"] or sum(r["hit"] for r in trials) != group["hits"]:
            raise ValueError("Inconsistent trial counts")
        for key in ("hits", "mae_cm"):
            metrics[f"{stage}_{key}"] = group[key]
    params = {k: v for k, v in report.items() if k not in ("results", "labels", "delta_norm")}
    params.update(source_sha256=sha(path), row_sha256=sha(row))
    store.mkdir(exist_ok=True, parents=True)
    client = get_client(f"sqlite:///{(store / 'tracking.db').as_posix()}")
    exp = exp_id(client, (store / "artifacts").as_uri(), name="simlab-smolvla")
    return log_once(
        client,
        exp,
        workflow,
        "shoulder-transfer",
        params,
        [(k, v, 0) for k, v in metrics.items()],
        [path, row, Path(__file__).with_name("smol_transfer.py")],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--workflow", required=True)
    args = parser.parse_args()
    print(track(args.folder, args.store.resolve(), args.workflow))
