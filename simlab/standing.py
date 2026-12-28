"""Evaluate articulated standing under reproducible torso pushes."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import atomic_json
from ops import sha

XML = Path(__file__).with_name("standing.xml")
PUSHES = (-120, -90, -60, -30, 30, 60, 90, 120)


def episode(model, force):
    data = mj.MjData(model)
    mj.mj_step(model, data, 250)
    data.body("torso").xfrc_applied[0] = force
    mj.mj_step(model, data, 50)
    data.xfrc_applied[:] = 0
    peak = 0.0
    height = float(data.qpos[2])
    for _ in range(150):
        mj.mj_step(model, data, 10)
        peak = max(peak, abs(float(data.qpos[0])))
        height = min(height, float(data.qpos[2]))
    mj.mj_forward(model, data)
    if not np.isfinite(data.qpos).all() or abs(data.time - 3.6) > 1e-8:
        raise ValueError("Invalid simulation trajectory")
    floor = model.geom("floor").id
    contacts = {
        int(model.geom_bodyid[g])
        for c in data.contact
        if floor in c.geom
        for g in c.geom
        if g != floor and c.dist <= 0
    }
    supported = all(model.body(side + "_foot").id in contacts for side in ("left", "right"))
    upright = data.body("torso").xmat[8] > np.cos(np.deg2rad(3))
    settled = np.linalg.norm(data.qvel[:3]) < 0.02 and np.max(np.abs(data.qvel[3:])) < 0.05
    return dict(
        force_n=force,
        peak_recovery_displacement_m=peak,
        min_height_m=height,
        both_feet=supported,
        recovered=bool(height > 0.75 and supported and upright and settled),
    )


def evaluate():
    model = mj.MjModel.from_xml_path(str(XML))
    controlled = [episode(model, f) for f in PUSHES]
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_ACTUATION
    passive = [episode(model, f) for f in PUSHES]
    return dict(
        mujoco=mj.__version__,
        xml=sha(XML),
        source=sha(Path(__file__)),
        controlled=controlled,
        passive=passive,
    )


def run(root, verify=False):
    path = root / "metrics.json"
    if verify:
        if json.loads((root / "release.json").read_text())["sha256"] != sha(path):
            raise ValueError("Metrics checksum mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
    report = evaluate()
    if verify:
        if json.loads(path.read_text()) != report:
            raise ValueError("Replay mismatch")
    else:
        atomic_json(path, report)
    counts = {
        key: sum(row["recovered"] for row in report[key]) for key in ("controlled", "passive")
    }
    print(counts)
    if counts["controlled"] != len(PUSHES) or counts["passive"] >= counts["controlled"]:
        raise ValueError("Standing gate failed")
    if not verify:
        atomic_json(root / "release.json", {"sha256": sha(path)})
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["evaluate", "verify"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.root, args.action == "verify")
