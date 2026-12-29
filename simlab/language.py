"""Translate a bounded push instruction into a visual feedback goal."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import perception as p
from lab import atomic_json
from mlops import exp_id, get_client, log_once, validate_id
from ops import sha

mj = p.mj
STARTS = (0.24, 0.28, 0.32, 0.36)
GOALS = (6, 10, 14)


def parse(text):
    match = re.fullmatch(
        r"(?:please )?(?:push|move|slide) (?:the )?orange (?:block|slider) "
        r"(?:by )?(6|10|14|six|ten|fourteen) ?(?:cm|centimeters?|centimetres?)[.!]?",
        " ".join(text.lower().split()),
    )
    if not match:
        raise ValueError("Expected a 6, 10 or 14 cm orange block command")
    word = match[1]
    return int({"six": "6", "ten": "10", "fourteen": "14"}.get(word, word)) / 100


def observe(renderer, data, cal):
    mj.mj_forward(data.model, data)
    renderer.update_scene(data, camera="rail_view")
    return float(np.polyval(cal, p.centroid(renderer.render())))


def episode(model, renderer, cal, policy, start, text, feedback, bias, planner=None):
    goal = parse(text)
    data = mj.MjData(model)
    data.joint("rail").qpos[0] = start
    initial = observe(renderer, data, cal)
    target = initial + goal
    # The cloned policy learned a 10 cm push. Translate the desired endpoint
    # into the equivalent starting coordinate for that policy.
    planned = (
        planner(initial, text) if planner else p.imitate.predict(policy, target - p.imitate.GOAL)
    )
    angle = 0.0
    pair = {model.geom(n).id for n in ("pusher", "block")}
    touched = False
    trace = []
    height = 1.0
    for i in range(60):
        # Both controllers start with the same one-second ramp.
        if i < 20:
            angle = planned * (i + 1) / 20
        elif feedback:
            observed = observe(renderer, data, cal)
            trace.append(round(observed - initial, 5))
            remaining = target - observed
            if i >= 30 and remaining > 0.002:
                angle = min(1.2, angle + min(0.012, 0.25 * remaining))
        # Unmodeled motor offset is applied by the plant, never seen by policy.
        data.actuator("reach").ctrl[0] = max(0.0, angle - bias)
        for _ in range(5):
            mj.mj_step(model, data, 5)
            touched |= any(set(c.geom) == pair and c.dist <= 0 for c in data.contact)
            height = min(height, float(data.qpos[2]))
    mj.mj_forward(model, data)
    moved = float(data.joint("rail").qpos[0]) - start
    error = abs(moved - goal)
    stable = height > 0.75 and data.body("torso").xmat[8] > np.cos(np.deg2rad(5))
    settled = abs(data.joint("rail").qvel[0]) < 0.02
    if abs(data.time - 3.0) > 1e-8 or not np.isfinite(data.qpos).all():
        raise ValueError("Invalid trajectory")
    return dict(
        command=text,
        start=start,
        goal=goal,
        bias=bias,
        feedback=feedback,
        initial_angle=planned,
        final_angle=angle,
        visual_trace=trace,
        moved=moved,
        error=error,
        contact=bool(touched),
        stable=bool(stable),
        settled=bool(settled),
        success=bool(touched and stable and settled and error <= 0.02),
    )


def evaluate(store):
    base = store / "camera" / "lesson-5"
    vision = json.loads((base / "vision.json").read_text())
    for name in ("policy.json", "camera.xml"):
        if sha(base / name) != vision["hashes"][name]:
            raise ValueError("Changed camera artifacts")
    policy = json.loads((base / "policy.json").read_text())
    model = mj.MjModel.from_xml_path(str(base / "camera.xml"))
    rows = []
    with mj.Renderer(model, 240, 320) as renderer:
        for start in STARTS:
            for goal in GOALS:
                for bias in (0.0, 0.10):
                    for feedback in (False, True):
                        rows.append(
                            episode(
                                model,
                                renderer,
                                vision["calibration"],
                                policy,
                                start,
                                f"Push the orange block {goal} cm",
                                feedback,
                                bias,
                            )
                        )
    metrics = {}
    for name, bias in (("normal", 0.0), ("offset", 0.10)):
        for mode, feedback in (("open", False), ("closed", True)):
            group = [r for r in rows if r["bias"] == bias and r["feedback"] == feedback]
            metrics[f"{name}_{mode}_hits"] = sum(r["success"] for r in group)
            metrics[f"{name}_{mode}_mae_cm"] = float(np.mean([r["error"] for r in group]) * 100)
    return dict(
        rows=rows,
        metrics=metrics,
        calibration=vision["calibration"],
        sources={
            f.name: sha(f)
            for f in [
                Path(__file__),
                Path(p.__file__),
                Path(p.imitate.__file__),
                base / "policy.json",
                base / "camera.xml",
            ]
        },
    )


def run(store, workflow):
    validate_id(workflow)
    report = evaluate(store)
    print(report["metrics"])
    root = store / "language" / workflow
    root.mkdir(exist_ok=True, parents=True)
    file = root / "results.json"
    if file.exists() and json.loads(file.read_text()) != report:
        raise ValueError("Use a new workflow ID for changed results")
    if not file.exists():
        atomic_json(file, report)
    client = get_client(f"sqlite:///{(store / 'tracking.db').as_posix()}")
    exp = exp_id(client, (store / "artifacts").as_uri(), name="simlab-language")
    base = store / "camera" / "lesson-5"
    print(
        log_once(
            client,
            exp,
            workflow,
            "visual-feedback",
            dict(source_sha256=sha(file), hz=20),
            [(k, v, 0) for k, v in report["metrics"].items()],
            [file, Path(__file__), base / "policy.json", base / "camera.xml"],
        )
    )
    if min(report["metrics"][s + "_closed_hits"] for s in ("normal", "offset")) < 10:
        raise ValueError("Feedback quality gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workflow", required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.workflow)
