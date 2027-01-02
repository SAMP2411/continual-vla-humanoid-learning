"""Induce one syringe slip during the walking and two-item sorting episode."""

import json
import sys
from pathlib import Path

import numpy as np
from g1_coil import OPEN, blend, contacts, run
from long_roll import columns, control, disturb, locate, stepper
from roll_place import Delivery


class Resume(Delivery):
    def finish(self, env, goal, hand, target):
        m, d, _, _, hold, cols = env
        # Return above the original pickup point before resuming the carry.
        for j in range(1, 81):
            self.step(env, target + (hold - target) * blend(j / 80), 1)
        return dict(retry_peak=self.peak, retry_min_z=self.low)


class Slip:
    wide = True

    def __init__(self, speed, height_mm=2):
        self.height_mm = height_mm
        self.speed = speed
        self.result = {}

    def recover(self, m, d, a, tick, target, hands, frames, forces):
        if a or tick not in (1250, 1425):
            return
        pads = [m.geom(k).id for k in ("thumb", "index")]
        syringe = d.body("syringe")
        if tick == 1250:
            self.before = syringe.xpos[2]
            self.original = m.geom_friction[pads].copy()
            m.geom_friction[pads] = [0.001, 0.00001, 0.00001]
            return
        m.geom_friction[pads] = self.original
        drop = float((self.before - syringe.xpos[2]) * 1000)
        if drop < 20 or {"thumb", "index"} <= contacts(m, d, "syringe"):
            raise RuntimeError(f"No slip: {drop}")
        self.regrasp(m, d, target, hands, frames, forces, drop)

    def regrasp(
        self,
        m,
        d,
        target,
        hands,
        frames,
        forces,
        drop=None,
        item=0,
        scan=None,
        settle=75,
        relief=0.04,
    ):
        advance = stepper(m, d)
        retry = Resume(relief)
        steps = 0

        def step(cmd, monitor=None):
            def record(state):
                nonlocal steps
                steps += 1
                if getattr(self, "physics_hook", None) is not None:
                    self.physics_hook(m, state)
                retry.monitor(state)
                forces[item] = np.maximum(
                    forces[item], [state.sensor(k).data[0] for k in ("thumb", "index")]
                )
                if steps % 20 == 0:
                    frames.append(state.qpos.copy())

            advance(cmd, record)

        cols = columns(m)
        opened = target.copy()
        opened[cols[7:]] = OPEN
        for _ in range(30):
            step(opened)
        if self.speed is None:
            for _ in range(settle):
                step(opened)
            trace = None
        else:
            trace = disturb(m, d, step, opened, self.speed, 0.08)
        if item:
            clear = opened.copy()
            clear[12] -= 0.48
            for j in range(1, 81):
                step(opened + (clear - opened) * blend(j / 80))
            goal = scan()
            for j in range(1, 81):
                step(clear + (opened - clear) * blend(j / 80))
        else:
            goal = locate(m, d)
        if goal is None:
            raise RuntimeError("No catheter in depth scan" if item else "No syringe in depth scan")
        goal[2] += self.height_mm / 1000
        prepare = getattr(self, "prepare", None)
        feedback = prepare(m, d, item, goal) if prepare else None
        env = (m, d, step, None, target.copy(), cols)
        saved = hands.qpos.copy()
        self.result = control(
            env, goal, delivery=retry, scratch=hands, item=item, feedback=feedback
        )
        hands.qpos[:] = saved
        if trace is None:
            return
        self.result.update(
            drop_mm=drop,
            travel_mm=float(trace[-1, 0] * 1000),
            rolling_ms=int(trace[:, 3].sum() * 10),
        )
        print(self.result, flush=True)


if __name__ == "__main__":
    seed, speed, *height = sys.argv[1:]
    slip = Slip(float(speed), int(height[0]) if height else 2)
    stats = run(int(seed), servo=slip)[2]
    r = slip.result
    stats["retry"] = r
    stats["success"] = bool(
        stats["success"]
        and r["retry_min_z"] > 0.68
        and r["held"] >= 200
        and r["lift"] > 75
        and 25 <= abs(r["travel_mm"]) <= 100
        and r["rolling_ms"] >= 50
    )
    stats.update(speed=slip.speed, height_mm=slip.height_mm)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/sort_{seed}_{speed}_{slip.height_mm}.json").write_text(json.dumps(stats, indent=2))
    print("Final score", stats["success"])
