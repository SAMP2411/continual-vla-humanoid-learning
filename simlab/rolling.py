"""Measure rolling on a tray following a lateral momentum disturbance."""

import numpy as np
from drop import Trial
from g1_coil import contacts, run


class Roll(Trial):
    def __init__(self, speed):
        super().__init__(0 if speed else None)
        self.speed = speed
        self.track = []
        self.track_roll = True
        self.refinements = []

    def step(self, m, d, a, tick, target, fingers):
        super().step(m, d, a, tick, target, fingers)
        if a or not self.speed or a in self.retries or not 1250 <= tick <= 1420:
            return
        body = d.body("syringe")
        addr = m.jnt_dofadr[m.body("syringe").jntadr[0]]
        if tick == 1350:
            # A controlled rolling start after landing. No position or orientation edits.
            d.qvel[addr] += self.speed
            d.qvel[addr + 4] += self.speed / 0.010
        self.track.append(
            [
                tick,
                *body.xpos.copy(),
                d.qvel[addr + 4],
                d.qvel[addr],
                bool({"rail0_-1", "rail0_1", "tray0"} & contacts(m, d, "syringe")),
            ]
        )

    def metrics(self):
        if not self.track:
            return {}
        p = np.array(self.track)
        # Compare tangential speeds after landing. Rotation around local barrel axis.
        p = p[p[:, 0] >= 1350]
        if len(p) < 2:
            return {}
        dx = (p[-1, 1] - p[0, 1]) * 1000
        floor = (p[:, 6] > 0) & (p[:, 0] > 1350)
        aligned = (
            floor
            & (np.abs(p[:, 5]) > 0.005)
            & (np.abs(p[:, 5] - 0.010 * p[:, 4]) < 0.5 * np.abs(p[:, 5]))
        )
        return dict(
            dx_mm=round(float(dx), 2),
            camera_updates=len(self.refinements),
            roll_rad=round(float(np.sum(p[floor, 4]) * 0.01), 3),
            rolling_ms=int(aligned.sum() * 10),
        )


if __name__ == "__main__":
    import sys

    t = Roll(float(sys.argv[1]))
    try:
        run(int(sys.argv[2]), trial=t)
    finally:
        print(
            t.metrics(),
            np.round(np.array(t.track)[-15:], 4),
            getattr(t, "fresh", None),
        )
