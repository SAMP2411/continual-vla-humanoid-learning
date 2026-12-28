"""Calibrate a fixed RGB camera and evaluate the frozen shoulder policy."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import imitate
import numpy as np
import push
from lab import atomic_json
from mlops import exp_id, get_client, log_once, validate_id
from ops import sha
from PIL import Image

mj = push.mj


def scene():
    root = ET.fromstring(push.scene())
    ET.SubElement(
        root.find("worldbody"),
        "camera",
        name="rail_view",
        pos=".22 -1.35 .94",
        xyaxes="1 0 0 0 0 1",
        fovy="33",
    )
    return ET.tostring(root, encoding="unicode")


def capture(model, renderer, start):
    data = mj.MjData(model)
    data.joint("rail").qpos[0] = start
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera="rail_view")
    return renderer.render().copy()


def centroid(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    y, x = np.where((r > 35) & (r > 1.45 * g) & (g > 1.4 * b))
    if len(x) < 100 or np.ptp(x) > 60 or np.ptp(y) > 70:
        raise ValueError("Missing or ambiguous orange target")
    return float(x.mean())


def command(rgb, calibration, policy):
    pixel = centroid(rgb)
    estimate = float(np.polyval(calibration, pixel))
    return pixel, estimate, imitate.predict(policy, estimate)


def evaluate(policy, root):
    root.mkdir(exist_ok=False, parents=True)
    xml = scene()
    (root / "camera.xml").write_text(xml, encoding="utf-8")
    model = mj.MjModel.from_xml_string(xml)
    rows = []
    with mj.Renderer(model, 240, 320) as renderer:
        pixels = [centroid(capture(model, renderer, s)) for s in imitate.TRAIN]
        calibration = np.polyfit(pixels, imitate.TRAIN, 1).tolist()
        for start in imitate.TEST:
            rgb = capture(model, renderer, start)
            pixel, estimate, angle = command(rgb, calibration, policy)
            Image.fromarray(rgb).save(root / f"frame-{round(start * 100)}.png")
            row = push.trial(model, start, angle)
            error = abs(row["distance_m"] - imitate.GOAL)
            rows.append(
                dict(
                    row,
                    pixel=pixel,
                    estimate_m=estimate,
                    angle=angle,
                    accurate=row["success"] and error <= 0.02,
                    error_m=error,
                )
            )
    oracle = imitate.score(model, lambda s: imitate.predict(policy, s))
    metrics = dict(
        position_mae_m=float(np.mean([abs(r["estimate_m"] - r["start_m"]) for r in rows])),
        push_mae_m=float(np.mean([r["error_m"] for r in rows])),
        accurate=sum(r["accurate"] for r in rows),
        oracle_mae_m=oracle["mae_m"],
        oracle_accurate=oracle["accurate"],
    )
    atomic_json(root / "policy.json", policy)
    report = dict(
        metrics=metrics,
        rows=rows,
        calibration=calibration,
        train_pixels=pixels,
        train_m=imitate.TRAIN,
        oracle=oracle,
        mujoco=mj.__version__,
        hashes={
            p.name: sha(p)
            for p in [
                *sorted(root.iterdir()),
                Path(__file__),
                Path(imitate.__file__),
                Path(push.__file__),
            ]
        },
    )
    atomic_json(root / "vision.json", report)
    return report


def run(policy_file, store, workflow):
    validate_id(workflow)
    root = store / "camera" / workflow
    report = evaluate(json.loads(policy_file.read_text()), root)
    metrics = report["metrics"]
    client = get_client(f"sqlite:///{(store / 'tracking.db').as_posix()}")
    experiment = exp_id(client, (store / "artifacts").as_uri(), name="simlab-camera")
    run_id = log_once(
        client,
        experiment,
        workflow,
        "rgb-shoulder",
        dict(
            source_sha256=sha(root / "vision.json"),
            policy_sha256=sha(policy_file),
            resolution="320x240",
            cases=len(imitate.TEST),
        ),
        [(k, v, 0) for k, v in metrics.items()],
        [*sorted(root.iterdir()), Path(__file__), Path(imitate.__file__), Path(push.__file__)],
    )
    print(run_id, metrics)
    if metrics["accurate"] < 10 or metrics["position_mae_m"] > 0.005:
        raise ValueError("Camera gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--workflow", required=True)
    args = parser.parse_args()
    run(args.policy, args.local.resolve(), args.workflow)
