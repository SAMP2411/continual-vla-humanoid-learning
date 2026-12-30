"""Disturb the grip without writing object state after initialization."""

from g1_coil import NAMES, OPEN, contacts


class Trial:
    def __init__(self, fault, guard=False):
        self.guard = guard
        self.overrides = []
        self.fault = fault
        self.retries = set()
        self.low = [0, 0]
        self.logs = [[], []]

    def randomize(self, m, d, rng):
        self.shift = rng.uniform([-0.002, -0.002], [0.002, 0.002])
        j = m.jnt_qposadr[m.body("catheter").jntadr[0]]
        d.qpos[j : j + 2] += self.shift
        self.pads = [m.geom(k).id for k in ("thumb", "index")]
        self.normal = m.geom_friction[self.pads].copy()

    def step(self, m, d, a, tick, target, fingers):
        if not 1100 <= tick <= 1425:
            return
        force = min(float(d.sensor(k).data[0]) for k in ("thumb", "index"))
        self.low[a] = self.low[a] + 1 if force < 0.001 else 0
        # Evaluation only. Neither height nor contact identity informs retry.
        self.logs[a].append(
            (
                tick,
                round(float(d.body(NAMES[a]).xpos[2]) * 1000, 2),
                {"thumb", "index"} <= contacts(m, d, NAMES[a]),
                round(force, 4),
            )
        )
        if self.fault == a and a not in self.retries and tick >= 1250:
            m.geom_friction[self.pads] = [0.001, 0.00001, 0.00001]
            if a:
                target[fingers] += min(1, (tick - 1250) / 40) * (OPEN - target[fingers])
            if tick == 1420:
                m.geom_friction[self.pads] = self.normal

    def retry(self, a, d):
        if self.low[a] < 5:
            return False
        if a in self.retries:
            raise RuntimeError("Lost grip twice")
        self.retries.add(a)
        self.low[a] = 0
        return True

    def permit_release(self, a, d, dest, updates):
        if not self.guard or updates <= 10:
            return False
        pads = ("thumb", "index")
        center = (d.geom("thumb").xpos + d.geom("index").xpos) / 2
        distance = float(sum((center[:2] - dest[:2]) ** 2) ** 0.5)
        forces = [float(d.sensor(p).data[0]) for p in pads]
        if distance < 0.010 and min(forces) > 0.001 and max(forces) < 10:
            self.overrides.append([a, round(distance * 1000, 3), forces])
            return True
        return False

    def summary(self, stats):
        out = dict(
            overrides=self.overrides,
            fault=self.fault,
            catheter_mm=(1000 * self.shift).round(3).tolist(),
            retries=sorted(self.retries),
            fresh=getattr(self, "fresh", None),
        )
        if self.fault is None:
            return out
        trace = self.logs[self.fault]
        cut = next((i for i in range(1, len(trace)) if trace[i][0] < trace[i - 1][0]), len(trace))
        first = trace[:cut]
        second = trace[cut:]
        held = [z for t, z, c, _ in first if c and t >= 1250]
        lost = [z for t, z, c, f in first if t > 1250 and not c and f < 0.001]
        regained = [z for t, z, c, _ in second if c]
        fall = round(max(held) - min(lost), 2) if held and lost else 0
        relift = round(max(regained) - min(regained), 2) if regained else 0
        out.update(
            fall_mm=fall,
            relift_mm=relift,
            recovered=bool(fall > 20 and relift > 75 and stats["success"]),
        )
        return out
