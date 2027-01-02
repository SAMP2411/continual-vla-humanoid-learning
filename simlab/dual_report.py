"""Audit both shards before publishing the frozen laptop results."""

import json
from pathlib import Path


def validate(rows):
    if [r["seed"] for r in rows] != list(range(4000, 4200)):
        raise ValueError("Missing or repeated trial")
    for row in rows:
        expected = ("control", "syringe", "syringe", "catheter", "catheter")[row["seed"] % 5]
        if expected != row["item"]:
            raise ValueError(row["seed"])
        if not row["success"]:
            continue
        if not all(row["placed"]) or row["walk_m"] < 0.50:
            raise ValueError("Invalid completion")
        if expected != "control":
            idx = int(expected == "catheter")
            if not (
                row["slip"]
                and row["drop"] > 15
                and row["duration"] == 220
                and row["delay"] >= 0
                and row["alarms"][idx] is not None
            ):
                raise ValueError("Unverified disturbance")
        for alarm, retry in zip(row["alarms"], row["retries"], strict=True):
            if alarm is not None and not (
                retry
                and retry["lift"] > 75
                and retry["held"] >= 200
                and retry["retry_peak"] < 10
                and retry["retry_min_z"] > 0.68
            ):
                raise ValueError("Unverified retry")


if __name__ == "__main__":
    root = Path(__file__).parent
    records = [
        json.loads(line)
        for start in (4000, 4100)
        for line in (root / f"runs/dual{start}.jsonl").read_text().splitlines()
    ]
    validate(records)
    (root / "desktop/dual.json").write_text(
        "\n".join(
            ["["]
            + [
                json.dumps(r, allow_nan=False) + ("," if i < 199 else "")
                for i, r in enumerate(records)
            ]
            + ["]", ""]
        )
    )
