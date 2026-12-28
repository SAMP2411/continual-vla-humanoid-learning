"""Clone a simulated teacher's shoulder commands, then score real rollouts."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import push
from lab import atomic_json
from mlops import exp_id, get_client, log_once, validate_id
from ops import sha

TRAIN = tuple(i / 100 for i in range(19, 44, 2))
TEST = tuple(i / 100 for i in range(20, 43, 2))
GOAL = 0.10
SEED = 7


def demonstrate(model, start):
    candidates = []
    for i in range(40, 121, 2):
        angle = i / 100
        result = push.trial(model, start, angle)
        if result["success"]:
            candidates.append((abs(result["distance_m"] - GOAL), angle))
    if not candidates or min(candidates)[0] > 0.02:
        raise ValueError(f"No valid demonstration at {start}")
    return min(candidates)[1]


def fit(demos):
    # Scale both variables to roughly [-1, 1] for the tanh network.
    starts, angles = np.asarray(demos).T
    x = (starts[:, None] - 0.31) / 0.12
    y = (angles - 0.70) / 0.4
    rng = np.random.default_rng(SEED)
    w, b, v = rng.normal(0, 0.5, (3, 16))
    offset = 0.0
    losses = []
    for epoch in range(3000):
        h = np.tanh(x * w + b)
        error = h @ v + offset - y
        if epoch % 100 == 0:
            losses.append((epoch, float(np.mean((error * 0.4) ** 2))))
        # Differentiate mean squared error before changing any weights.
        grad = 2 * error / len(y)
        hidden = grad[:, None] * v * (1 - h**2)
        w -= 0.04 * (hidden * x).sum(axis=0)
        b -= 0.04 * hidden.sum(axis=0)
        v -= 0.04 * (h.T @ grad)
        offset -= 0.04 * grad.sum()
    return dict(w=w.tolist(), b=b.tolist(), v=v.tolist(), offset=float(offset)), losses


def predict(policy, start):
    if not TRAIN[0] <= start <= TRAIN[-1]:
        raise ValueError("Outside demonstration range")
    h = np.tanh(((start - 0.31) / 0.12) * np.array(policy["w"]) + policy["b"])
    return float(np.clip(0.70 + 0.4 * (h @ policy["v"] + policy["offset"]), 0.4, 1.2))


def score(model, command):
    rows = []
    for start in TEST:
        angle = command(start)
        row = push.trial(model, start, angle)
        error = abs(row["distance_m"] - GOAL)
        rows.append(
            dict(row, angle=angle, error_m=error, accurate=row["success"] and error <= 0.02)
        )
    return dict(
        rows=rows,
        accurate=sum(r["accurate"] for r in rows),
        original=sum(r["success"] for r in rows),
        mae_m=sum(r["error_m"] for r in rows) / len(rows),
    )


def train(root):
    root.mkdir(exist_ok=False, parents=True)
    xml = push.scene()
    (root / "scene.xml").write_text(xml, encoding="utf-8")
    model = push.mj.MjModel.from_xml_string(xml)
    demos = [(start, demonstrate(model, start)) for start in TRAIN]
    atomic_json(root / "demos.json", demos)
    policy, losses = fit(demos)
    atomic_json(root / "policy.json", policy)
    loaded = json.loads((root / "policy.json").read_text())
    report = dict(
        learned=score(model, lambda s: predict(loaded, s)),
        fixed=score(model, lambda s: 0.85),
        losses=losses,
        mujoco=push.mj.__version__,
        numpy=np.__version__,
        hashes={
            p.name: sha(p) for p in [*sorted(root.iterdir()), Path(__file__), Path(push.__file__)]
        },
    )
    atomic_json(root / "comparison.json", report)
    return report


def track(root, report, workflow, uri, location=None):
    client = get_client(uri)
    metrics = [("angle_mse", loss, step) for step, loss in report["losses"]]
    for name in ("learned", "fixed"):
        metrics.extend(
            (name + "_" + k, report[name][k], 0) for k in ("mae_m", "accurate", "original")
        )
    run_id = log_once(
        client,
        exp_id(client, location, name="simlab-imitation"),
        workflow,
        "shoulder-cloning",
        dict(
            source_sha256=sha(root / "comparison.json"),
            seed=SEED,
            demonstrations=len(TRAIN),
            cases=len(TEST),
            goal_m=GOAL,
        ),
        metrics,
        [*sorted(root.iterdir()), Path(__file__), Path(push.__file__)],
    )
    print("MLflow", run_id)
    if report["learned"]["accurate"] < 10 or report["learned"]["mae_m"] >= report["fixed"]["mae_m"]:
        raise ValueError("Imitation gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    validate_id(args.workflow)
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    location = None
    if args.local:
        store = args.local.resolve()
        store.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{(store / 'tracking.db').as_posix()}"
        location = (store / "artifacts").as_uri()
    if not uri:
        parser.error("Provide --local or MLFLOW_TRACKING_URI")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / "experiment"
        result = train(root)
        for key in ("learned", "fixed"):
            print(key, {k: v for k, v in result[key].items() if k != "rows"})
        track(root, result, args.workflow, uri, location)
