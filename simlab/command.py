"""Run one guarded simulation command using a completed local release."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import adapt
import language as lab
import numpy as np
from lab import atomic_json
from monitor import audit
from ops import sha


def execute(root, text, start_cm, offset=False, feedback=True):
    goal = lab.parse(text)
    if not 24 <= start_cm <= 38:
        raise ValueError("Choose a start between 24 and 38 cm")
    if json.loads((root / "pipeline.json").read_text())["status"] != "complete":
        raise ValueError("Incomplete pipeline")
    store = root / "robotics"
    camera = store / "camera" / "lesson-5"
    adapted = store / "adapted"
    receipt = json.loads((store / "release-1-audit.json").read_text())
    if receipt["alerts"] or audit(receipt["metrics"]):
        raise ValueError("Release did not pass")
    for path in (camera / "vision.json", adapted / "pretrained.json", adapted / "delta.json"):
        if sha(path) != receipt["files"][path.name]:
            raise ValueError(f"Changed artifact {path.name}")
    vision = json.loads((camera / "vision.json").read_text())
    xml = camera / "camera.xml"
    if sha(xml) != vision["hashes"][xml.name]:
        raise ValueError("Camera model changed")
    weights = json.loads((adapted / "pretrained.json").read_text())
    head = np.array(weights["head"])
    if offset:
        head += json.loads((adapted / "delta.json").read_text())["delta"]

    def planner(position, command):
        if not 0.23 <= position <= 0.39:
            raise ValueError("Camera estimate outside working area")
        features = adapt.features(position, command)
        h = adapt.hidden(features, np.asarray(weights["w"]), np.asarray(weights["b"]))
        return float(np.clip(h @ head, 0.4, 1.2))

    model = lab.mj.MjModel.from_xml_path(str(xml))
    with lab.mj.Renderer(model, 240, 320) as renderer:
        result = lab.episode(
            model,
            renderer,
            vision["calibration"],
            None,
            start_cm / 100,
            text,
            feedback,
            0.10 if offset else 0.0,
            planner,
        )
    folder = store / "commands"
    folder.mkdir(exist_ok=True)
    atomic_json(folder / f"{uuid4().hex}.json", result)
    print(
        f"Requested {goal * 100:.0f} cm, moved {result['moved'] * 100:.2f} cm, "
        f"feedback frames {len(result['visual_trace'])}, success {result['success']}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("instruction")
    parser.add_argument("--start-cm", type=int, default=29)
    parser.add_argument("--adapted-offset", action="store_true")
    parser.add_argument("--single-image", action="store_true")
    args = parser.parse_args()
    if not execute(
        args.root, args.instruction, args.start_cm, args.adapted_offset, not args.single_image
    )["success"]:
        raise SystemExit(1)
