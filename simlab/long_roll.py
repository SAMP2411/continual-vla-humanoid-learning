"""G1 recovery from rolling after an actual loss of grip."""

from pathlib import Path

import mujoco as mj
import numpy as np
from g1_coil import CLOSED, OPEN, PAD, ROT, blend, contacts, ik, scene
from servo_capture import STATE
from servo_data import columns


def start():
    m = scene(wide=True)
    ref = np.load(Path(__file__).with_name("roll_start.npz"))
    m.actuator_gainprm[:12, 0] = 1900
    m.actuator_biasprm[:12, 1] = -1900
    m.actuator_biasprm[:12, 2] *= 2.3
    d = mj.MjData(m)
    mj.mj_setState(m, d, ref["state"][0], STATE)
    mj.mj_forward(m, d)
    cols = columns(m)
    advance = stepper(m, d)
    pads = [m.geom(k).id for k in ("thumb", "index")]
    original = m.geom_friction[pads].copy()

    syringe = d.body("syringe")
    trace = []
    for j, target in enumerate(ref["targets"][0, :125]):
        if j == 90:
            m.geom_friction[pads] = [0.001, 0.00001, 0.00001]
        advance(target)
        trace.append((float(syringe.xpos[2]), {"thumb", "index"} <= contacts(m, d, "syringe")))
    m.geom_friction[pads] = original
    print("drop", max(z for z, c in trace if c), syringe.xpos, trace[-1], flush=True)
    assert max(z for z, c in trace if c) - trace[-1][0] > 0.02 and not trace[-1][1]
    hold = target.copy()
    hold[cols[7:]] = OPEN
    for _ in range(30):
        advance(hold)
    state = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, state, STATE)
    return m, d, advance, state, hold, cols


def roll(env, speed, damping=0.08):
    m, d, advance, state, hold, cols = env
    mj.mj_setState(m, d, state, STATE)
    mj.mj_forward(m, d)
    return disturb(m, d, advance, hold, speed, damping)


def disturb(m, d, advance, hold, speed, damping):
    body = d.body("syringe")
    addr = m.jnt_dofadr[m.body("syringe").jntadr[0]]
    m.dof_damping[addr] = damping
    x0 = body.xpos[0]
    d.qvel[addr] += speed
    d.qvel[addr + 4] += speed / 0.01
    samples = []
    for i in range(100):
        advance(hold)
        vx, w = d.qvel[addr], d.qvel[addr + 4]
        on = bool({"tray0", "rail0_-1", "rail0_1"} & contacts(m, d, "syringe"))
        matched = on and abs(vx) > 0.005 and abs(vx - w * 0.01) < 0.5 * abs(vx)
        samples.append([body.xpos[0] - x0, vx, w, matched])
    return np.array(samples)


def locate(m, d):
    # Cast depth rays from both torso cameras through a workspace grid.
    points = []
    for side in ["left", "right"]:
        cam = d.cam(side)
        x, y = np.mgrid[0.29:0.55:0.002, -0.238:-0.14:0.004]
        rays = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.754)]) - cam.xpos
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        local = rays @ cam.xmat.reshape(3, 3)
        rays = np.ascontiguousarray(
            rays[
                (abs(local[:, 1]) < -0.70 * local[:, 2]) & (abs(local[:, 0]) < -0.933 * local[:, 2])
            ]
        )
        ids = np.empty(len(rays), np.int32)
        dist = np.empty(len(rays))
        mj.mj_multiRay(
            m,
            d,
            cam.xpos,
            rays.ravel(),
            np.array([1, 1, 1, 0, 1, 1], np.uint8),
            True,
            -1,
            ids,
            dist,
            None,
            len(rays),
            1.5,
        )
        p = cam.xpos + dist[:, None] * rays
        points.extend(p[(p[:, 2] > 0.757) & (p[:, 2] < 0.767)])
    if len(points) < 8:
        return None
    p = np.asarray(points)
    top = np.percentile(p[:, 2], 95)
    return np.array(
        [
            np.median(p[p[:, 2] > top - 0.001, 0]),
            np.mean([p[:, 1].min(), p[:, 1].max()]),
            top - 0.010,
        ]
    )


def control(
    env,
    goal,
    policy=None,
    record=None,
    stabilize=False,
    delivery=None,
    scratch=None,
    item=0,
    feedback=None,
):
    name = ("syringe", "catheter")[item]
    m, d, advance, state, hold, cols = env
    arm = m.actuator_trnid[cols[:7], 0]
    q = m.jnt_qposadr[arm]
    hand = mj.MjData(m) if scratch is None else scratch
    hand.qpos[:] = d.qpos
    origin = d.body("right_wrist_yaw_link").xpos + ROT @ PAD
    start = d.body(name).xpos.copy()
    target = hold.copy()
    contact = 0
    peak = 0.0
    miss = 0.0
    for j in range(165):
        # Move above the estimate, descend, close and raise.
        mix = blend(j / 40)
        pos = origin + (goal - origin) * mix
        pos[2] = (
            origin[2] + (goal[2] - origin[2]) * blend((j - 38) / 40) + 0.10 * blend((j - 101) / 40)
        )
        close = blend((j - 80) / 20)
        force = np.array([d.sensor(s).data[0] for s in ["thumb", "index"]])
        if feedback is not None:
            pos, close = feedback(j, pos, close, force, mix)
        hand.qpos[:7] = d.qpos[:7]
        if delivery is not None:
            target[12] = hold[12] + delivery.turn(goal) * mix
        hand.qpos[m.jnt_qposadr[m.actuator_trnid[12, 0]]] = target[12]
        features = np.r_[pos - d.qpos[:3], d.qpos[4:7], close, np.minimum(force, 10)]
        if policy is None:
            ik(m, hand, "right_wrist_yaw_link", pos - ROT @ PAD, ROT, arm, 3)
            target[cols] = np.r_[
                hand.qpos[q],
                OPEN
                + (CLOSED[item] - OPEN)
                * close
                * (1 - (0 if item else 0.008) * np.tanh(force.mean() / 2)),
            ]
            if record is not None:
                record.append(np.r_[features, target[cols]])
        else:
            command = policy(features)
            if stabilize:
                # A bounded learned arm proposal followed by a Cartesian tracking correction.
                hand.qpos[q] += np.clip(command[:7] - hand.qpos[q], -0.012, 0.012)
                ik(m, hand, "right_wrist_yaw_link", pos - ROT @ PAD, ROT, arm, 2)
                command[:7] = hand.qpos[q]
            target[cols] = command
        if delivery is None:
            advance(target)
        else:
            delivery.step(env, target, close)
        if j == 99:
            miss = float(
                np.linalg.norm(
                    (d.geom("thumb").xpos + d.geom("index").xpos) / 2 - d.body(name).xpos
                )
            )
        if d.body(name).xpos[2] - start[2] > 0.075 and {"thumb", "index"} <= contacts(m, d, name):
            contact += 10
        peak = max(peak, float(force.max()))
    result = dict(
        lift=round(float(d.body(name).xpos[2] - start[2]) * 1000, 1),
        held=contact,
        peak=round(peak, 2),
        error=round(miss * 1000, 2),
    )
    if delivery is not None:
        result.update(delivery.finish(env, goal, hand, target))
    return result


def collect(n=80):
    env = start()
    rng = np.random.default_rng(921)
    trials = []
    for i in range(n):
        speed = (-1) ** i * rng.uniform(0.36, 1.0)
        roll(env, speed)
        m, d = env[:2]
        p = locate(m, d)
        if p is None:
            continue
        p[0] += rng.uniform(-0.001, 0.001)
        rows = []
        stats = control(env, p, record=rows)
        if stats["held"] >= 200 and stats["lift"] > 75:
            trials.append(rows)
        if i % 10 == 9:
            print("teacher", i + 1, len(trials), flush=True)
    np.savez_compressed(
        Path(__file__).with_name("roll_teacher.npz"), examples=np.array(trials, dtype=np.float32)
    )


def stepper(m, d):
    v = m.jnt_dofadr[m.actuator_trnid[:29, 0]]

    def advance(target, monitor=None):
        for _ in range(5):
            d.ctrl[:] = target
            d.ctrl[:29] += d.qfrc_bias[v] / m.actuator_gainprm[:29, 0]
            fb = 0.5 * (1000 * d.qpos[[5, 4]] + 80 * d.qvel[[4, 3]]) / 1900
            d.ctrl[4:6] += fb
            d.ctrl[10:12] += fb
            mj.mj_step(m, d)
            if monitor is not None:
                monitor(d)

    return advance


if __name__ == "__main__":
    collect()
