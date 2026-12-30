"""Randomized right-arm and two-digit grip/lift demonstrations in MuJoCo."""

import json

import mujoco as mj
import numpy as np
from g1_coil import CLOSED, DIGITS, NAMES, OPEN, contacts, scene
from servo_capture import END, ROOT, START, STATE


def columns(m):
    return np.array(list(range(22, 29)) + [m.actuator(s).id for s in DIGITS])


def sense(m, d, a, target, cols):
    ids = m.actuator_trnid[cols, 0]
    error = target[cols] - d.qpos[m.jnt_qposadr[ids]]
    rate = d.qvel[m.jnt_dofadr[ids]]
    touch = np.array([d.sensor(k).data[0] for k in ("thumb", "index")])
    return np.r_[a, error, rate, touch]


def teacher(x):
    a = int(x[0])
    f = x[-2:]
    load = np.tanh(f.mean() / (2 if not a else 0.36))
    trim = np.clip(0.035 * x[1:14] - 0.00035 * x[14:27], -0.001, 0.001)
    trim[:7] += load * np.array([-0.0006, 0.0003, 0.0001, 0.0004, 0, -0.0002, 0.0002])
    trim[7:] -= load * 0.008 * (CLOSED[a] - OPEN)
    return trim


def rollout(m, ref, seed, policy=teacher):
    a = seed % 2
    name = NAMES[a]
    rng = np.random.default_rng(seed)
    dx, dy = rng.uniform(-1, 1, 2) * [0.0012, 0.001]
    friction = rng.uniform(1.15, 1.65)
    for k in ("thumb", "index"):
        m.geom(k).friction[0] = friction
    d = mj.MjData(m)
    mj.mj_setState(m, d, ref["state"][a], STATE)
    addr = m.jnt_qposadr[m.body(name).jntadr[0]]
    d.qpos[addr : addr + 2] += [dx, dy]
    mj.mj_forward(m, d)
    cols = columns(m)
    v = m.jnt_dofadr[m.actuator_trnid[:29, 0]]
    start = d.body(name).xpos[2]
    rows = []
    held = 0
    for i in range(END - START):
        if i % 5 == 0:
            target = ref["targets"][a, i // 5].copy()
            x = sense(m, d, a, target, cols)
            delta = policy(x)
            rows.append(np.r_[x, target[cols], delta])
            target[cols] += delta
        d.ctrl[:] = target
        d.ctrl[:29] += d.qfrc_bias[v] / m.actuator_gainprm[:29, 0]
        feedback = 0.5 * (1000 * d.qpos[[5, 4]] + 80 * d.qvel[[4, 3]]) / 1900
        d.ctrl[4:6] += feedback
        d.ctrl[10:12] += feedback
        mj.mj_step(m, d)
        if d.body(name).xpos[2] > 0.811 and {"thumb", "index"} <= contacts(m, d, name):
            held += 1
    lift = float(d.body(name).xpos[2] - start) * 1000
    report = dict(
        seed=seed,
        item=name,
        shift_mm=[dx * 1000, dy * 1000],
        friction=friction,
        lift_mm=lift,
        held_ms=held * 2,
        success=bool(held > 100 and lift > 75 and d.qpos[2] > 0.68),
    )
    return np.asarray(rows, dtype=np.float32), report


def setup():
    m = scene()
    m.actuator_gainprm[:12, 0] = 1900
    m.actuator_biasprm[:12, 1] = -1900
    m.actuator_biasprm[:12, 2] *= 2.3
    return m, dict(np.load(ROOT / "reference.npz"))


if __name__ == "__main__":
    import sys

    m, ref = setup()
    examples = []
    reports = []
    for seed in range(int(sys.argv[1])):
        x, r = rollout(m, ref, seed)
        reports.append(r)
        if r["success"]:
            examples.append(x)
        if seed % 20 == 1:
            print(seed + 1, len(examples), r, flush=True)
    (ROOT / "trials.json").write_text(json.dumps(reports, indent=2))
    np.savez_compressed(
        ROOT / "servo.npz", data=examples, seeds=[r["seed"] for r in reports if r["success"]]
    )
