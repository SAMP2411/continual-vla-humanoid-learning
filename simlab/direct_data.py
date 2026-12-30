"""Collect synchronized teacher commands, live pressure and left camera frames."""

from pathlib import Path

import numpy as np
from drop import Trial
from g1_coil import run
from PIL import Image
from servo_data import columns, sense, teacher


def collect(seed):
    root = Path(__file__).parent / "runs" / "direct" / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    records = []

    def camera(a, tick, r, d, *args):
        if 800 <= tick < 1550:
            r.update_scene(d, camera="left")
            Image.fromarray(r.render()).resize((320, 240)).save(
                root / f"{a}_{tick}.jpg", quality=91
            )

    def record(m, d, a, tick, target):
        if 800 <= tick < 1550:
            ids = columns(m)
            x = sense(m, d, a, target, ids)
            pos = target[ids] - x[1:14]
            target[ids] += teacher(x)
            records.append(np.r_[a, tick, x[-2:], pos, target[ids]])

    try:
        stats = run(seed, trial=Trial(None), hook=camera, servo=record)[2]
        if stats["success"] and len(records) == 300:
            np.save(root / "rows.npy", records)
    except RuntimeError as err:
        print(seed, err, flush=True)


if __name__ == "__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(1) as pool:
        list(pool.map(collect, map(int, sys.argv[1:])))
