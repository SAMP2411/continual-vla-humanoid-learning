"""Publish every matched pair, including early stops, for local inspection."""

import json
from pathlib import Path


def load(name):
    rows = [json.loads(line) for line in Path("runs", name + ".jsonl").read_text().splitlines()]
    if [r["seed"] for r in rows] != list(range(6000, 6020)):
        raise ValueError("Missing or repeated layout")
    return rows


def compare(before, after):
    pairs = []
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in ("seed", "item", "tick", "catheter_mm", "speed")):
            raise ValueError("Mismatched layout")
        for r in (a, b):
            if r["success"] and not (all(r["placed"]) and max(map(max, r["peak_N"])) <= 10):
                raise ValueError("Invalid pass")
        pairs.append(dict(baseline=a, student=b))
    return pairs


if __name__ == "__main__":
    pairs = compare(load("paired6000"), load("learned6000"))
    for name in ("baseline", "student"):
        results = [p[name] for p in pairs]
        for kind in ("control", "syringe", "catheter"):
            group = [r for r in results if r["item"] == kind]
            print(name, kind, sum(r["success"] for r in group), "/", len(group))
        print("retries", sum(len(r["traces"]) for r in results))
    print(
        "changed",
        [
            p["student"]["seed"]
            for p in pairs
            if p["baseline"]["success"] != p["student"]["success"]
        ],
    )
    Path("desktop/paired.json").write_text(json.dumps(pairs, indent=2, allow_nan=False) + "\n")
