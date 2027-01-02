"""Collect paired camera, tactile and command traces or run a compact recovery policy."""

import sys
from pathlib import Path

import numpy as np
from dual_sort import Both, run, trial
from g1_coil import SRC
from PIL import Image
from recovery_policy import PROMPTS


class Capture(Both):
    def __init__(self, renderer, seed, folder, model):
        super().__init__(renderer)
        self.seed, self.folder, self.model = seed, folder, model
        self.traces = []

    def prepare(self, m, d, item, goal):
        # Keep the commanded task separate from the disturbance schedule.
        prompt = PROMPTS[item]
        self.renderer.update_scene(d, camera="left")
        image = Image.fromarray(self.renderer.render()).resize((160, 120))
        stem = f"{self.seed}_{item}"
        if self.folder:
            image.save(self.folder / (stem + ".jpg"), quality=92)
        delta = (goal[0] - SRC) * 1000
        # Probe both sides of the measured center. Keep half the layouts unperturbed.
        shift = (0, 0, -9, 9)[(self.seed // 5) % 4] if self.folder else 0
        info = dict(stem=stem, prompt=prompt, x_mm=round(delta, 4), shift_mm=shift, samples=[])
        self.traces.append(info)
        if self.model:
            shift = self.model.aim(prompt, delta, image)
            info["max_grip_change"] = 0.0
            info["shift_mm"] = shift

        def update(j, pos, close, force, mix):
            pos[0] += 0.001 * shift * mix
            if self.model:
                nominal = close
                close = self.model.grip(prompt, delta, close, force)
                info["max_grip_change"] = max(info["max_grip_change"], abs(close - nominal))
            info["samples"].append([round(float(x), 5) for x in (*force, close)])
            return pos, close

        return update


def evaluate(folder=None, model=None, replay=None):
    if folder:
        folder.mkdir(parents=True, exist_ok=True)

    def simulate(m, r, seed, gait):
        xy = np.random.default_rng(seed + 73000).uniform([-0.005, -0.004], [0.005, 0.004])
        agent = Capture(r, seed, folder, model)
        row = trial(m, r, seed, gait, agent, xy, replay=replay)
        row["catheter_mm"] = (xy * 1000).round(4).tolist()
        for info in agent.traces:
            i = PROMPTS.index(info["prompt"])
            retry = row["retries"][i]
            info["recovered"] = bool(
                retry
                and retry["lift"] > 75
                and retry["held"] >= 200
                and retry["retry_peak"] < 10
                and retry["retry_min_z"] > 0.68
            )
            if not folder:
                info["steps"] = len(info.pop("samples"))
        row["traces"] = agent.traces
        return row

    return simulate


if __name__ == "__main__":
    mode, first, count, output = sys.argv[1:]
    if mode == "collect":
        test = evaluate(Path("runs/recovery_frames"))
    elif mode == "baseline":
        test = evaluate()
    else:
        from recovery_policy import Policy

        test = evaluate(model=Policy(Path(mode)))
    run(int(first), int(count), Path(output), test)
