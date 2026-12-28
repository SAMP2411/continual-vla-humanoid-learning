"""Reward-based search over a periodic joint policy with pitch feedback."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import atomic_json
from standing import XML


def rollout(model, params, seconds=3.0, velocity=0.0, sample=None):
    d = mj.MjData(model)
    d.qvel[0] = velocity
    frequency, stride, lift, bend, tilt, phase, ankle, gain = params
    feet = [model.body(side + "_foot").id for side in ("left", "right")]
    steps = 0
    last = 0
    slip = 0.0
    peak = 0.0
    floor = model.geom("floor").id
    for i in range(round(seconds * 50)):
        a = 2 * np.pi * frequency * i / 50
        ramp = min(i / 20, 1.0)
        pitch = 2 * d.qpos[5]
        d.ctrl[0] = tilt * ramp
        for sign, j in ((1, 1), (-1, 4)):
            knee = ramp * (bend + lift * max(0.0, sign * np.sin(a + phase)))
            hip = ramp * stride * sign * np.cos(a) - knee / 2
            d.ctrl[j : j + 3] = (hip, knee, -hip - knee + ankle * ramp + gain * pitch)
        mj.mj_step(model, d, 10)
        if sample and i % 3 == 0:
            sample(d)
        if d.qpos[2] < 0.70 or abs(pitch) > 0.5 or abs(d.qpos[4]) > 0.2:
            return dict(reward=-2 + i / (seconds * 50), fell=True)
        peak = max(peak, abs(pitch))
        support = 0
        contacts = {
            int(model.geom_bodyid[g])
            for c in d.contact
            if floor in c.geom and c.dist <= 0
            for g in c.geom
            if g != floor
        }
        for index, foot in enumerate(feet):
            if foot in contacts:
                support += 1 << index
                velocity6 = np.empty(6)
                mj.mj_objectVelocity(model, d, mj.mjtObj.mjOBJ_BODY, foot, velocity6, 0)
                slip += abs(velocity6[3]) * 0.02
        if support in (1, 2) and support != last:
            last = support
            steps += 1
    distance = float(d.qpos[0])
    reward = distance - 0.3 * slip - 0.2 * peak + 0.025 * min(steps, seconds * 3) - abs(d.qpos[1])
    return dict(
        reward=float(reward),
        distance=distance,
        slip=float(slip),
        steps=max(steps - 1, 0),
        fell=False,
    )


def train(out):
    model = mj.MjModel.from_xml_path(str(XML))
    rng = np.random.default_rng(42)
    mean = np.array([1.7, 0.1, 0.4, 0.12, 0.02, 0.0, 0.0, 0.4])
    std = np.array([0.3, 0.05, 0.15, 0.06, 0.05, 0.45, 0.04, 0.5])
    history = []
    best = -100.0
    for gen in range(10):
        population = rng.normal(mean, std, (24, 8)).clip(
            [1, 0.03, 0.15, 0, -0.2, -1, -0.12, -2], [2.5, 0.32, 1.0, 0.4, 0.2, 1, 0.12, 2]
        )
        scores = np.array(
            [
                min(rollout(model, row, 4.0, v)["reward"] for v in (-0.04, 0.04))
                for row in population
            ]
        )
        elite = population[scores.argsort()[-6:]]
        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 0.002
        if scores.max() > best:
            best = scores.max()
            policy = population[scores.argmax()]
        history.append(float(best))
        if gen % 3 == 0:
            print(gen, best, flush=True)
    velocities = [-0.035, -0.025, -0.015, 0.015, 0.025, 0.035]
    results = [rollout(model, policy, 6.0, v) for v in velocities]
    print(policy, results)
    atomic_json(
        out,
        dict(
            policy=policy.tolist(), results=results, velocities=velocities, history=history, seed=42
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    train(parser.parse_args().out)
