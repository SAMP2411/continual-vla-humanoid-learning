"""Camera/language selects a grip expert context for the continuous touch servo."""

import json
from pathlib import Path

from g1_coil import DIGITS, OPEN, run
from servo_data import columns, sense
from servo_eval import load


class Hybrid:
    def __init__(self, predict, correct, fault=None, retry=True):
        self.predict, self.correct = predict, correct
        self.fault, self.retry = fault, retry
        self.attempted = set()
        self.events = []
        self.commands = 0
        self.choice = 2

    def decide(self, a, tick, r, d):
        self.choice = self.predict(a, tick, r, d)
        self.events.append([a, tick, self.choice])
        return self.choice

    def missed(self, a, d):
        forces = [float(d.sensor(k).data[0]) for k in ("thumb", "index")]
        if min(forces) > 0.001:
            return False
        self.events.append(["miss", a, forces])
        if not self.retry or a in self.attempted:
            raise RuntimeError("Missing pinch pressure")
        self.attempted.add(a)
        return True

    def control(self, m, d, a, tick, target):
        if 800 <= tick < 1550 and self.choice in (0, 1):
            ids = columns(m)
            target[ids] += self.correct(sense(m, d, self.choice, target, ids))
            self.commands += 1
        if self.fault == a and a not in self.attempted and 875 <= tick < 1075:
            target[[m.actuator(k).id for k in DIGITS]] = OPEN


def benchmark(predict):
    correct = load("tactile.npz")
    rows = []
    for seed, fault, retry in [
        (4201, None, True),
        (4202, None, True),
        (4203, 0, False),
        (4203, 0, True),
        (4204, 1, False),
        (4204, 1, True),
    ]:
        agent = Hybrid(predict, correct, fault, retry)
        try:
            stats = run(seed, policy=agent.decide, servo=agent.control, recovery=agent.missed)[2]
        except RuntimeError as err:
            stats = dict(success=False, error=str(err))
        row = dict(
            seed=seed,
            fault=fault,
            retry=retry,
            events=agent.events,
            commands=agent.commands,
            stats=stats,
        )
        print("FUSED", json.dumps(row), flush=True)
        rows.append(row)
        Path("fusion.json").write_text(json.dumps(rows, indent=2))
