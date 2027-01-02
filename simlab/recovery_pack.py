"""Store simulated training frames and synchronized traces without test layouts."""

import json
import zipfile
from pathlib import Path


def delivered(row, trace):
    item = int(trace["stem"].split("_")[1])
    return bool(
        trace["recovered"]
        and row.get("placed", [False, False])[item]
        and max(row["peak_N"][item]) < 10
    )


def pack():
    source = Path("runs/rec5000.jsonl")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if [r["seed"] for r in rows] != list(range(5000, 5040)):
        raise ValueError("Incomplete collection")
    traces = []
    for r in rows:
        for t in r["traces"]:
            if len(t["samples"]) != 165 or not t["stem"].startswith(str(r["seed"]) + "_"):
                raise ValueError("Invalid trace")
            traces.append(
                dict(
                    t,
                    delivered=delivered(r, t),
                    seed=r["seed"],
                    full_task=r["success"],
                    catheter_mm=r["catheter_mm"],
                )
            )
    if {t["delivered"] for t in traces} != {False, True}:
        raise ValueError("Need both outcomes")
    with zipfile.ZipFile("recovery_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("traces.json", json.dumps(traces, allow_nan=False))
        for t in traces:
            name = t["stem"] + ".jpg"
            z.write(Path("runs/recovery_frames") / name, name)
    print(len(traces), "attempts,", sum(t["delivered"] for t in traces), "successful deliveries")


if __name__ == "__main__":
    pack()
