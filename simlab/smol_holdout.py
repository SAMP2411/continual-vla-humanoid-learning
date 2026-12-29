"""Run a saved shoulder row on four additional start positions using local CPU inference."""

import argparse
from pathlib import Path

import smol_transfer as v

STARTS = (25.5, 27, 31, 35)


@v.torch.inference_mode()
def predict(cache, weights, output):
    if output.exists():
        raise FileExistsError(output)
    v.torch.set_num_threads(1)
    robot = v.p.mj.MjModel.from_xml_string(v.p.scene())
    with v.p.mj.Renderer(robot, 240, 320) as renderer:
        frames = {s: v.p.capture(robot, renderer, s / 100).copy() for s in STARTS}
    model = v.backbone(cache, "cpu", mapped=True)
    row = v.load_file(weights)["row"]
    head = model.action_out_proj
    with v.torch.no_grad():
        head.weight[0].copy_(row[:-1])
        head.bias[0].copy_(row[-1])
    plans = []
    for start, frame in frames.items():
        for cm in v.GOALS:
            x = v.encode(model, frame, f"Push the orange block {cm} cm", "cpu")
            angle = float((0.7 - 0.4 * head(x)[0]).clamp(0.36, 1.2))
            plans.append(dict(start=start, goal=cm, angle=angle))
        print("Planned", start, flush=True)
    v.atomic_json(
        output, dict(row_sha=v.hashlib.sha256(weights.read_bytes()).hexdigest(), plans=plans)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    predict(args.cache, args.weights, args.output)
