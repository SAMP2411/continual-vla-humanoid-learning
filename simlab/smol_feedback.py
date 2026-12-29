"""Replay recorded SmolVLA plans with and without live camera corrections."""

import argparse
import json
from pathlib import Path

import language as lab
from ops import sha


def compare(report, vision, fresh=False):
    runs = []
    plans = report["plans"] if fresh else report["results"]["after"]["trials"]
    starts = (25.5, 27, 31, 35) if fresh else (25, 29, 33, 37)
    pairs = {(s, g) for s in starts for g in lab.GOALS}
    if len(plans) != len(pairs) or {(p["start"], p["goal"]) for p in plans} != pairs:
        raise ValueError("Expected 12 distinct paired plans")
    robot = lab.mj.MjModel.from_xml_string(lab.p.scene())
    with lab.mj.Renderer(robot, 240, 320) as renderer:
        for plan in plans:
            angle = plan["angle"]
            if not 0.36 <= angle <= 1.2:
                raise ValueError("Invalid shoulder command")
            for bias in (0.0, 0.1):
                for feedback, reserve in ((False, 0), (True, 0), (True, 0.1)):
                    runs.append(
                        lab.episode(
                            robot,
                            renderer,
                            vision["calibration"],
                            None,
                            plan["start"] / 100,
                            f"Push the orange block {plan['goal']} cm",
                            feedback,
                            bias,
                            planner=lambda _, text, a=angle - reserve: a,
                        )
                    )
                    runs[-1]["reserve"] = reserve
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metrics", "vision", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = compare(
        json.loads(args.metrics.read_text()), json.loads(args.vision.read_text()), args.fresh
    )
    lab.atomic_json(
        args.output, dict(plans_sha=sha(args.metrics), calibration_sha=sha(args.vision), rows=rows)
    )
    for offset in (0.0, 0.1):
        for active, margin in ((False, 0), (True, 0), (True, 0.1)):
            group = [
                r
                for r in rows
                if r["bias"] == offset and r["feedback"] == active and r["reserve"] == margin
            ]
            print(
                offset,
                active,
                margin,
                sum(r["success"] for r in group),
                100 * sum(r["error"] for r in group) / len(group),
            )
