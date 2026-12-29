"""Collect paired pre-action RGB, joint state and DFQ commands from successful episodes."""

import json
from pathlib import Path

from g1_coil import run
from PIL import Image

OUT = Path(__file__).parent / "runs" / "coil_data"


def collect(seed):
    rows = []

    def record(a, tick, r, d, q, fingers, target, mix, close):
        r.update_scene(d, camera="left")
        rgb = Image.fromarray(r.render()).resize((320, 240))
        rows.append(
            (
                rgb,
                dict(
                    seed=seed,
                    tick=tick,
                    task=["place syringe", "place catheter"][a],
                    joints=d.qpos[q[fingers]].tolist(),
                    command=target[fingers].tolist(),
                    grip=float(close),
                    mix=float(mix),
                    touch=[float(d.sensor(n).data[0]) for n in ("thumb", "index")],
                ),
            )
        )

    try:
        stats = run(seed, hook=record)[2]
    except RuntimeError as err:
        print(seed, err, flush=True)
        return
    if not stats["success"]:
        return
    path = OUT / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    for i, (rgb, row) in enumerate(rows):
        row["image"] = f"{i}.jpg"
        rgb.save(path / row["image"], quality=91)
    (path / "data.json").write_text(json.dumps(dict(stats=stats, rows=[row for _, row in rows])))
    print(seed, len(rows), flush=True)


if __name__ == "__main__":
    import sys

    for seed in sys.argv[1:]:
        collect(int(seed))
