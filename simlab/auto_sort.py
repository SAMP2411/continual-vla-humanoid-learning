"""Randomized walking and sorting with tactile loss detection."""

import json
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_coil import OPEN, contacts, episode, scene
from sort_retry import Slip


class Loss:
    """100 Hz hysteresis. Require a firm grasp before reporting loss."""

    def __init__(self):
        self.good = self.bad = 0
        self.armed = False

    def update(self, closed, forces, require_both=False):
        if not closed:
            self.__init__()
            return False
        self.good = self.good + 1 if min(forces) > 0.2 else 0
        self.armed |= self.good >= 4
        self.bad = self.bad + 1 if (max if require_both else min)(forces) < 0.05 else 0
        return self.armed and self.bad >= 3


class Autonomous(Slip):
    def __init__(self):
        super().__init__(None)
        self.loss = Loss()
        self.alarm = None

    def sense(self, m, d, a, close, target, hands, frames, forces):
        if a or self.result:
            return
        readings = [d.sensor(k).data[0] for k in ("thumb", "index")]
        if self.loss.update(close > 0.98, readings) and self.alarm is None:
            self.alarm = round(d.time, 4)
        height = np.mean([d.geom(n).xpos[2] for n in ("thumb", "index")])
        if self.alarm is not None and height > 0.85:
            self.regrasp(m, d, target, hands, frames, forces)


class Fault:
    """Simulation-only intervention. No references to the detector."""

    def __init__(self, seed, legacy=False, item=0):
        self.item = item
        self.legacy = legacy
        self.deadline = None
        self.duration_ms = None
        rng = np.random.default_rng(seed + 3000)
        self.when = None if seed % 5 == 0 else int(rng.integers(244, 256)) * 5
        self.speed = float(rng.choice([-1, 1]) * rng.uniform(0.24, 0.62))
        self.drop = None
        self.slipped = False

    def apply(self, m, d, a, tick, target=None, fingers=None):
        if a != self.item or self.when is None:
            return
        pads = [m.geom(n).id for n in ("thumb", "index")]
        name = ("syringe", "catheter")[a]
        body = d.body(name)
        if tick == self.when:
            self.gripped = {"thumb", "index"} <= contacts(m, d, name)
            self.z = float(body.xpos[2])
            self.deadline = d.time + 0.220
            m.geom_friction[pads] = [0.001, 0.00001, 0.00001]
        if a and self.when <= tick < self.when + 75:
            # Partial actuator opening simulates loss of grip on the thin tube.
            target[fingers] += 0.38 * (OPEN - target[fingers])
        if tick == self.when + 85:
            self.drop = round(1000 * (self.z - body.xpos[2]), 2)
            self.slipped = bool(
                self.gripped and self.drop > 15 and not {"thumb", "index"} <= contacts(m, d, name)
            )
            if self.slipped and not a:
                addr = m.jnt_dofadr[m.body("syringe").jntadr[0]]
                m.dof_damping[addr] = 0.08
                d.qvel[addr] += self.speed
                d.qvel[addr + 4] += self.speed / 0.01
        if tick == self.when + 110 and self.legacy:
            m.geom_friction[pads] = self.original
        self.advance(m, d)

    def advance(self, m, d):
        if self.legacy or self.deadline is None or d.time + 1e-8 < self.deadline:
            return
        pads = [m.geom(n).id for n in ("thumb", "index")]
        m.geom_friction[pads] = self.original
        self.duration_ms = round(1000 * (d.time - self.deadline + 0.220))
        self.deadline = None


def batch(first, n, path, mode="normal"):
    m = scene(wide=True)
    gait = {}
    bias = m.actuator_biasprm.copy()
    friction = m.geom_friction.copy()
    damping = m.dof_damping.copy()
    done = (
        {json.loads(line)["seed"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    with mj.Renderer(m, 480, 640) as r:
        for seed in range(first, first + n):
            if seed in done:
                continue
            t = time.monotonic()
            m.actuator_biasprm[:] = bias
            m.geom_friction[:] = friction
            m.dof_damping[:] = damping
            fault = Fault(seed, legacy=mode == "legacy")
            if mode == "late" and (fault.when or 0) < 1265:
                continue
            fault.original = friction[[m.geom(n).id for n in ("thumb", "index")]]
            agent = Autonomous()
            try:
                stats = episode(
                    m, r, seed, 1, None, None, agent, None, None, gait=gait, fault=fault
                )
                row = stats[2]
            except RuntimeError as err:
                if str(err) not in (
                    "No syringe in depth scan",
                    "Pinch or alignment lost",
                    "No cylinder in tray",
                    "Missing rim",
                ):
                    raise
                row = dict(seed=seed, success=False, error=str(err))
            retry = agent.result
            row["delay_ms"] = (
                round(1000 * (agent.alarm - 11) - 2 * fault.when)
                if fault.when and agent.alarm
                else None
            )
            if fault.slipped or agent.alarm is not None:
                row["success"] = bool(
                    row["success"]
                    and retry
                    and retry["retry_min_z"] > 0.68
                    and retry["lift"] > 75
                    and retry["held"] >= 200
                )
            row.update(
                duration_ms=fault.duration_ms,
                injected_tick=fault.when,
                speed=fault.speed if fault.when else None,
                slip=fault.slipped,
                drop_mm=fault.drop,
                alarm=agent.alarm,
                retry=retry,
            )
            with path.open("a") as f:
                print(json.dumps(row), file=f)
            print(
                seed,
                round(time.monotonic() - t, 1),
                fault.drop,
                agent.alarm,
                retry.get("lift"),
                row["success"],
                row.get("error"),
                flush=True,
            )


if __name__ == "__main__":
    batch(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
