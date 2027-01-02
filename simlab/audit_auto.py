"""Validate raw results and keep the physics-clock rerun separate."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    lines = (ROOT / f"runs/auto_{name}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def summarize(rows):
    slipped = [r for r in rows if r["slip"]]
    alarms = [r for r in slipped if r["alarm"] is not None]
    controls = [r for r in rows if r["injected_tick"] is None]
    delays = [r["delay_ms"] for r in alarms]
    return dict(
        tasks=len(rows),
        passed=sum(r["success"] for r in rows),
        slipped=len(slipped),
        alarms=len(alarms),
        recovered=sum(r["success"] for r in alarms),
        controls=len(controls),
        false_alarms=sum(r["alarm"] is not None for r in controls),
        control_passes=sum(r["success"] for r in controls),
        median_delay_ms=median(delays),
        range_ms=[min(delays), max(delays)],
        aborted=sum("error" in r for r in rows),
        over_force=sum(max(map(max, r["peak_N"])) >= 10 for r in rows if "peak_N" in r),
    )


def validate(rows, late):
    if [r["seed"] for r in rows] != list(range(1000, 1200)):
        raise ValueError("Missing or repeated main seed")
    original = [r for r in rows if (r["injected_tick"] or 0) >= 1265]
    if len(original) != len(late):
        raise ValueError("Incomplete late-slip data")
    for a, b in zip(original, late, strict=True):
        if b["duration_ms"] != 220 or any(
            a[k] != b[k] for k in ("seed", "injected_tick", "speed", "drop_mm")
        ):
            raise ValueError(f"Unmatched disturbance for {a['seed']}")
    return dict(
        initial=summarize(rows),
        before=summarize(original),
        after=summarize(late),
        regained=[
            b["seed"]
            for a, b in zip(original, late, strict=True)
            if b["success"] and not a["success"]
        ],
        lost=[
            b["seed"]
            for a, b in zip(original, late, strict=True)
            if a["success"] and not b["success"]
        ],
    )


if __name__ == "__main__":
    rows = read("a") + read("b")
    late = read("late")
    summary = validate(rows, late)
    print(summary)
    for name, value in [
        ("autonomous.json", rows),
        ("desktop/audit.json", dict(summary=summary, late=late)),
    ]:
        (ROOT / name).write_text(json.dumps(value, indent=2) + "\n")
