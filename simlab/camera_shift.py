"""Move the camera 2 cm and compare stale versus refreshed calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
import perception as p


def check(root):
    policy = json.loads((root / "policy.json").read_text())
    saved = json.loads((root / "vision.json").read_text())
    model = p.mj.MjModel.from_xml_path(str(root / "camera.xml"))
    model.camera("rail_view").pos[0] += 0.02
    with p.mj.Renderer(model, 240, 320) as renderer:
        pixels = [p.centroid(p.capture(model, renderer, s)) for s in p.imitate.TRAIN]
        updated = np.polyfit(pixels, p.imitate.TRAIN, 1)
        frames = [(s, p.capture(model, renderer, s)) for s in p.imitate.TEST]
    results = {}
    for name, calibration in [("stale", saved["calibration"]), ("updated", updated)]:
        errors = []
        accurate = rejected = 0
        for start, rgb in frames:
            estimate = np.polyval(calibration, p.centroid(rgb))
            errors.append(abs(estimate - start))
            if not p.imitate.TRAIN[0] <= estimate <= p.imitate.TRAIN[-1]:
                rejected += 1
                continue
            _, _, angle = p.command(rgb, calibration, policy)
            row = p.push.trial(model, start, angle)
            accurate += int(row["success"] and abs(row["distance_m"] - p.imitate.GOAL) <= 0.02)
        results[name] = dict(
            accurate=accurate, rejected=rejected, position_mae_mm=float(np.mean(errors) * 1000)
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root), indent=2))
