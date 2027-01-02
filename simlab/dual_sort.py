"""Two-item tactile feedback. Fault labels are used only for scoring."""

import json
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from auto_sort import Fault, Loss
from g1_coil import NAMES, contacts, episode, observe, scene
from sort_retry import Slip


class Both(Slip):
    def __init__(self, renderer):
        super().__init__(None)
        self.renderer = renderer
        self.detectors = [Loss(), Loss()]
        self.alarms = [None, None]
        self.retries = [None, None]
        self.active = 0
        self.pinched = [None, None]

    def sense(self, m, d, a, close, target, hands, frames, forces):
        self.active = a
        if self.retries[a] is not None:
            return
        pads = ("thumb", "index")
        readings = [d.sensor(k).data[0] for k in pads]
        if (
            self.detectors[a].update(close > 0.98, readings, require_both=bool(a))
            and self.alarms[a] is None
        ):
            self.pinched[a] = set(pads) <= contacts(m, d, NAMES[a])
            self.alarms[a] = round(d.time, 4)
        if self.alarms[a] is None:
            return
        height = np.mean([d.geom(n).xpos[2] for n in pads])
        if height < 0.85 or (a and d.time - self.alarms[a] < 0.17):
            return

        def scan():
            return observe(m, d, self.renderer)[1]

        self.height_mm = 0 if a else 2
        self.regrasp(
            m,
            d,
            target,
            hands,
            frames,
            forces,
            item=a,
            scan=scan if a else None,
            settle=95 if a else 140,
            relief=0 if a else 0.045,
        )
        self.retries[a] = self.result


def trial(m, r, seed, gait, agent=None, catheter_xy=None, replay=None):
    item = int(seed % 5 in (3, 4))
    fault = Fault(seed, item=item)
    fault.original = m.geom_friction[[m.geom(n).id for n in ("thumb", "index")]]
    agent = agent or Both(r)
    try:
        _, frames, row = episode(
            m,
            r,
            seed,
            1,
            None,
            None,
            agent,
            None,
            None,
            gait=gait,
            fault=fault,
            catheter_xy=catheter_xy,
        )
        if replay is not None:
            replay.extend(frames)
    except RuntimeError as err:
        if str(err) not in (
            "No catheter in depth scan",
            "No syringe in depth scan",
            "Pinch or alignment lost",
            "No cylinder in tray",
            "Missing rim",
        ):
            raise
        row = dict(seed=seed, success=False, error=str(err), phase=NAMES[agent.active])
    alarm = agent.alarms[item]
    delay = round(1000 * (alarm - 11 - 6 * item) - 2 * fault.when) if alarm and fault.when else None
    if fault.when is not None:
        row["success"] = bool(
            row["success"]
            and fault.slipped
            and delay is not None
            and delay >= 0
            and fault.duration_ms == 220
        )
    for i, stamp in enumerate(agent.alarms):
        if stamp is not None:
            retry = agent.retries[i]
            row["success"] = bool(
                row["success"]
                and retry
                and retry["lift"] > 75
                and retry["held"] >= 200
                and retry["retry_min_z"] > 0.68
                and retry["retry_peak"] < 10
            )
    row.update(
        item=NAMES[item] if fault.when else "control",
        tick=fault.when,
        slip=fault.slipped,
        drop=fault.drop,
        speed=fault.speed if not item and fault.when else None,
        duration=fault.duration_ms,
        delay=delay,
        alarms=agent.alarms,
        pinched_at_alarm=agent.pinched,
        retries=agent.retries,
    )
    return row


def run(first, count, file, evaluate=trial):
    m = scene(wide=True)
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 480
    m.vis.quality.shadowsize = 2048
    m.vis.quality.offsamples = 4
    gait = {}
    arrays = [m.actuator_biasprm, m.actuator_gainprm, m.geom_friction, m.dof_damping]
    initial = [x.copy() for x in arrays]
    done = (
        {json.loads(line)["seed"] for line in file.read_text().splitlines()}
        if file.exists()
        else set()
    )
    with mj.Renderer(m, 480, 640) as r:
        for seed in range(first, first + count):
            if seed in done:
                continue
            for x, v in zip(arrays, initial, strict=True):
                x[:] = v
            start = time.monotonic()
            row = evaluate(m, r, seed, gait)
            with file.open("a") as f:
                print(json.dumps(row), file=f)
            print(
                seed,
                round(time.monotonic() - start, 1),
                row["item"],
                row["drop"],
                row["alarms"],
                row["success"],
                row.get("error"),
                flush=True,
            )


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
