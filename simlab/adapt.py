"""Distill a small visual-feature and command policy and adapt its output head."""

import argparse
import json
from pathlib import Path

import language as lab
import numpy as np
from lab import atomic_json

TEST = (0.25, 0.29, 0.33, 0.37)


def features(position, text):
    # Position is estimated from RGB. Only the distance token varies the action.
    cm = round(100 * lab.parse(text))
    return [(position - 0.31) / 0.08] + [float(cm == g) for g in lab.GOALS]


def hidden(x, w, b):
    return np.tanh(np.asarray(x) @ w + b)


def train(root):
    base = root / "camera" / "lesson-5"
    old = json.loads((base / "policy.json").read_text())
    cal = json.loads((base / "vision.json").read_text())["calibration"]
    demos = json.loads((root / "language" / "feedback-2" / "results.json").read_text())["rows"]
    model = lab.mj.MjModel.from_xml_path(str(base / "camera.xml"))
    rng = np.random.default_rng(42)
    w = rng.normal(0, 0.5, (4, 32))
    b = rng.normal(0, 0.5, 32)
    folder = root / "adapted"
    folder.mkdir(exist_ok=True)
    with lab.mj.Renderer(model, 240, 320) as renderer:

        def read(start):
            return float(np.polyval(cal, lab.p.centroid(lab.p.capture(model, renderer, start))))

        x, y = [], []
        for start in (0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38):
            position = read(start)
            for cm in lab.GOALS:
                x.append(features(position, f"push orange block {cm} cm"))
                y.append(lab.p.imitate.predict(old, position + cm / 100 - 0.1))
        h = hidden(x, w, b)
        head = np.linalg.solve(h.T @ h + 0.0001 * np.eye(32), h.T @ y)
        atomic_json(
            folder / "pretrained.json", dict(w=w.tolist(), b=b.tolist(), head=head.tolist())
        )
        # Fit a regularized change from successful closed-loop demonstrations.
        data = [r for r in demos if r["feedback"] and r["bias"] and r["success"]]
        z = hidden([features(read(r["start"]), r["command"]) for r in data], w, b)
        delta = np.linalg.solve(
            z.T @ z + 0.1 * np.eye(32), z.T @ ([r["final_angle"] for r in data] - z @ head)
        )
        atomic_json(folder / "delta.json", dict(delta=delta.tolist()))
        results = {}
        for name, weights, feedback in (
            ("base", head, False),
            ("adapted", head + delta, False),
            ("monitored", head + delta, True),
        ):

            def planner(position, text, params=weights):
                return float(np.clip(hidden(features(position, text), w, b) @ params, 0.4, 1.2))

            rows = [
                lab.episode(
                    model,
                    renderer,
                    cal,
                    old,
                    start,
                    f"Slide the orange slider by {cm} cm",
                    feedback,
                    0.1,
                    planner,
                )
                for start in TEST
                for cm in lab.GOALS
            ]
            results[name] = dict(
                rows=rows,
                hits=sum(r["success"] for r in rows),
                mae_cm=float(100 * np.mean([r["error"] for r in rows])),
            )
            print(name, results[name]["hits"], results[name]["mae_cm"])
        atomic_json(folder / "evaluation.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    train(parser.parse_args().root)
