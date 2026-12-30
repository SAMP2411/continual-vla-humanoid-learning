"""Matched post-slip syringe pickup and green-box delivery trials."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_coil import CLOSED, OPEN, PAD, ROT, X, blend, contacts, ik, placement
from long_roll import control, locate, roll, start


class Delivery:
    def __init__(self, relief):
        self.relief = relief
        self.peak = self.pressure = 0.0
        self.low = float("inf")

    def turn(self, goal):
        return 0.14 * np.clip((goal[0] - 0.48) / 0.025, 0, 1) if self.relief else 0.0

    def monitor(self, d):
        self.pressure = max(float(d.sensor(n).data[0]) for n in ("thumb", "index"))
        self.peak = max(self.peak, self.pressure)
        self.low = min(self.low, float(d.qpos[2]))

    def step(self, env, target, close):
        _, _, advance, _, _, cols = env
        cmd = target.copy()
        adjustment = self.relief * close * np.clip((self.pressure - 3) / 3, 0, 1)
        cmd[cols[7:]] -= adjustment * (CLOSED[0] - OPEN)
        advance(cmd, self.monitor)

    def finish(self, env, goal, hand, target):
        m, d, _, _, _, cols = env
        arm = m.actuator_trnid[cols[:7], 0]
        yaw = m.jnt_qposadr[m.actuator_trnid[12, 0]]
        recovery_peak = self.peak
        initial_yaw = target[12]
        released = False
        for j in range(260):
            mix = blend(j / 100)
            pos = goal + (np.array([X, 0, goal[2]]) - goal) * mix
            pos[2] += 0.10 - 0.033 * blend((j - 100) / 30) + 0.07 * blend((j - 167) / 40)
            hand.qpos[:7] = d.qpos[:7]
            target[12] = hand.qpos[yaw] = initial_yaw + (0.5 - initial_yaw) * mix
            ik(m, hand, "right_wrist_yaw_link", pos - ROT @ PAD, ROT, arm, 4)
            target[cols[:7]] = hand.qpos[m.jnt_qposadr[arm]]
            if j == 135:
                center = (d.geom("thumb").xpos + d.geom("index").xpos) / 2
                released = bool(
                    np.linalg.norm(center[:2] - pos[:2]) < 0.015
                    and {"thumb", "index"} <= contacts(m, d, "syringe")
                )
            close = 1 - blend((j - 135) / 25) if released else 1
            target[cols[7:]] = OPEN + (CLOSED[0] - OPEN) * close * 0.992
            self.step(env, target, close)
        margin, placed = placement(m, d)
        return dict(
            recovery_peak=recovery_peak,
            full_peak=self.peak,
            released=released,
            placed=placed[0],
            margin=margin[0],
            standing=self.low > 0.68,
        )


def run(seed, count, relief, env=None):
    env = env or start()
    m, d = env[:2]
    scratch = mj.MjData(m)
    rows = []
    for i in range(seed, seed + count * 30):
        rng = np.random.default_rng(i)
        speed = (-1) ** i * rng.uniform(0.4, 1.05)
        damping = rng.uniform(0.055, 0.16)
        friction = rng.uniform(1.18, 1.62)
        for name in ("thumb", "index"):
            m.geom(name).friction[0] = friction
        trace = roll(env, speed, damping)
        dx = float(trace[-1, 0] * 1000)
        if not (75 <= abs(dx) <= 100 and trace[:, 3].sum() >= 5 and dx * speed > 0):
            continue
        row = dict(seed=i, dx=dx, success=False)
        goal = locate(m, d)
        if goal is not None:
            row.update(control(env, goal, delivery=Delivery(relief), scratch=scratch))
            row["success"] = (
                row["held"] >= 200
                and row["lift"] > 75
                and row["full_peak"] < 10
                and row["standing"]
                and row["placed"]
                and row["released"]
            )
        print(i, round(dx), row.get("full_peak"), row["success"], flush=True)
        rows.append(row)
        if len(rows) == count:
            return rows
    raise RuntimeError("Insufficient long rolls")


if __name__ == "__main__":
    seed, count, relief = sys.argv[1:]
    rows = run(int(seed), int(count), float(relief))
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/place_{seed}_{relief}.json").write_text(json.dumps(rows, indent=2))
    print(sum(r["success"] for r in rows), len(rows))
