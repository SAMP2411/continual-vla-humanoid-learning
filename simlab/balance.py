"""Tune and verify a fixed-foot ankle controller in MuJoCo."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import atomic_json
from ops import sha

XML = Path(__file__).with_name("balance.xml")
TRAIN = (-0.18, -0.08, 0.08, 0.18)
HOLDOUT = (-0.22, -0.13, 0.13, 0.22)


def episode(model, gains, tilt, viewer=None, shared=None):
    data = shared if shared is not None else mj.MjData(model)
    mj.mj_resetData(model, data)
    data.qpos[0] = tilt
    kp, kd = gains
    cost = 0.0
    for step in range(400):
        # Spring torque corrects lean. Damping brakes the return swing.
        data.ctrl[0] = -kp * data.qpos[0] - kd * data.qvel[0]
        mj.mj_step(model, data)
        angle, speed = float(data.qpos[0]), float(data.qvel[0])
        if not np.isfinite([angle, speed]).all():
            raise ValueError("Invalid simulation state")
        cost += angle**2 + 1e-7 * float(data.actuator_force[0]) ** 2
        if viewer and step % 4 == 0:
            viewer.sync()
            time.sleep(0.02)
        if abs(angle) >= 0.6:
            return 100.0, False
    return cost / 400, abs(angle) < 0.01 and abs(speed) < 0.03


def evaluate(model, gains, tilts):
    results = [episode(model, gains, tilt) for tilt in tilts]
    return dict(
        loss=sum(r[0] for r in results) / len(results), recovered=sum(r[1] for r in results)
    )


def train(root):
    root.mkdir(parents=True, exist_ok=False)
    model = mj.MjModel.from_xml_path(str(XML))
    trials = [
        dict(gains=g, **evaluate(model, g, TRAIN))
        for g in product((500, 800, 1200, 1600), (100, 200, 300))
    ]
    best = min(trials, key=lambda row: (-row["recovered"], row["loss"]))
    scores = evaluate(model, best["gains"], HOLDOUT)
    report = dict(
        xml=sha(XML),
        source=sha(Path(__file__)),
        mujoco=mj.__version__,
        trials=trials,
        baseline=evaluate(model, (0, 0), HOLDOUT),
        gains=best["gains"],
        holdout=scores,
    )
    atomic_json(root / "metrics.json", report)
    if scores["recovered"] != len(HOLDOUT):
        raise ValueError("Recovery gate failed")
    atomic_json(root / "release.json", {"metrics": sha(root / "metrics.json")})


def verify(root, watch=False):
    release = json.loads((root / "release.json").read_text())
    path = root / "metrics.json"
    if sha(path) != release["metrics"]:
        raise ValueError("Metrics checksum mismatch")
    report = json.loads(path.read_text())
    if (report["xml"], report["source"], report["mujoco"]) != (
        sha(XML),
        sha(Path(__file__)),
        mj.__version__,
    ):
        raise ValueError("Simulation version mismatch")
    model = mj.MjModel.from_xml_path(str(XML))
    scores = evaluate(model, report["gains"], HOLDOUT)
    if scores != report["holdout"] or scores["recovered"] != len(HOLDOUT):
        raise ValueError("Replay failed")
    print(report["gains"], scores, "baseline", report["baseline"])
    if watch:
        from mujoco import viewer

        shared = mj.MjData(model)
        with viewer.launch_passive(model, shared) as window:
            for tilt in HOLDOUT:
                episode(model, report["gains"], tilt, window, shared)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "verify", "watch"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "train":
        train(args.root)
    verify(args.root, args.action == "watch")
