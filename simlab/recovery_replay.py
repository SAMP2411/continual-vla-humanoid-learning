"""Re-simulate the first held-out catheter disturbance with the deployed student."""

from pathlib import Path

import mujoco as mj
from g1_coil import scene
from recovery_lab import evaluate
from recovery_policy import Policy
from replay_retry import render


def record():
    m = scene(wide=True)
    m.vis.quality.shadowsize = 2048
    m.vis.quality.offsamples = 4
    frames = []
    simulate = evaluate(model=Policy(Path("student.json")), replay=frames)
    with mj.Renderer(m, 480, 640) as r:
        row = simulate(m, r, 6003, {})
    print(row["traces"], flush=True)
    if not row["success"] or not row["traces"]:
        raise RuntimeError("Could not reproduce the learned recovery")
    render(m, frames, "learned.mp4", row["alarms"][1])


if __name__ == "__main__":
    record()
