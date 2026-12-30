"""Apply a bounded 100 Hz residual on top of the G1 reference controller."""

import json
from pathlib import Path

import numpy as np
from g1_coil import run
from servo_capture import END, START
from servo_data import columns, rollout, sense, setup


def load(path, mask=False):
    params = dict(np.load(path, allow_pickle=False))

    def predict(x):
        x = x.copy()
        if mask:
            x[-2:] = 0
        z = (x - params["mu"]) / params["sigma"]
        for k in (0, 2, 4):
            z = params[f"{k}.weight"] @ z + params[f"{k}.bias"]
            if k != 4:
                z = z / (1 + np.exp(-np.clip(z, -60, 60)))
        return np.clip(z * params["scale"], -0.006, 0.006)

    return predict


def evaluate(path):
    report = {}
    m, ref = setup()
    for mask in (False, True):
        predict = load(path, mask)
        rows = [rollout(m, ref, i, predict)[1] for i in range(1000, 1020)]
        report["masked" if mask else "tactile"] = rows
        print("masked", mask, "lifts", sum(r["success"] for r in rows), flush=True)
    del m, ref
    predict = load(path)
    report["full"] = []
    for seed in [3031, 3032]:
        commands = []

        def servo(m, d, a, tick, target):
            if START <= tick < END:
                cols = columns(m)
                x = sense(m, d, a, target, cols)
                correction = predict(x)
                commands.append(correction)
                target[cols] += correction

        try:
            stats = run(seed, servo=servo)[2]
        except RuntimeError as err:
            stats = dict(seed=seed, success=False, error=str(err))
        stats["commands"] = len(commands)
        if commands:
            stats["max_mrad"] = float(np.max(np.abs(commands)) * 1000)
        report["full"].append(stats)
        Path("servo_eval.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import sys

    evaluate(sys.argv[1])
