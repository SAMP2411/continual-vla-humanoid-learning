"""Single-step SmolVLA transfer using one pretrained action channel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import perception as p
import torch
from lab import atomic_json
from safetensors.torch import load_file, save_file

BASE = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
TRAIN = (24, 26, 28, 30, 32, 34, 36, 38)
TEST = (25, 29, 33, 37)
GOALS = (6, 10, 14)


def backbone(cache, device, mapped=False):
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download, snapshot_download
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    checkpoint = cache / "model.safetensors"
    if not checkpoint.exists():
        hf_hub_download("lerobot/smolvla_base", "model.safetensors", revision=BASE, local_dir=cache)
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected checkpoint")
    vlm = cache / "vlm"
    if not (vlm / "tokenizer.json").exists():
        snapshot_download(
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            revision=VISION,
            allow_patterns=["*.json", "merges.txt"],
            local_dir=vlm,
        )
    cfg = SmolVLAConfig(
        device=device,
        vlm_model_name=str(vlm.resolve()),
        load_vlm_weights=False,
        chunk_size=1,
        n_action_steps=1,
        num_steps=1,
        prefix_length=0,
    )
    with init_empty_weights():
        model = VLAFlowMatching(cfg)
    weights = {k.removeprefix("model."): v for k, v in load_file(checkpoint).items()}
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    print("Verified", len(model.state_dict()), "checkpoint tensors", flush=True)
    # Avoid slow emulated BF16 arithmetic on older CPUs and T4s. Leave the
    # unused vocabulary head and embedding lookup at checkpoint precision.
    model.eval().requires_grad_(False).to(device=device)
    vlm = model.vlm_with_expert.get_vlm_model()
    for module in (vlm.vision_model, vlm.connector, vlm.text_model.layers):
        if not mapped:
            module.float()
            continue
        # CPU evaluation can keep the FP32 copy on disk to limit Windows commit usage.
        import tempfile

        for param in module.parameters():
            if param.dtype == torch.float32:
                continue
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                view = torch.from_file(
                    str(path), shared=True, size=param.numel(), dtype=torch.float32
                )
                param.data = view.view_as(param).copy_(param)
            finally:
                path.unlink(missing_ok=True)
    return model


@torch.no_grad()
def encode(model, frame, command, device):
    # At t=1 with zero initial noise, velocity targets are negative actions.
    image = torch.tensor(frame, device=device).permute(2, 0, 1).float()[None] / 127.5 - 1
    image = torch.nn.functional.interpolate(image, size=(512, 512), mode="bilinear")
    tok = model.vlm_with_expert.processor.tokenizer(command + "\n", return_tensors="pt")
    zero = torch.zeros(1, 1, 32, device=device)
    features = []
    hook = model.action_out_proj.register_forward_pre_hook(
        lambda module, args: features.append(args[0])
    )
    try:
        model(
            [image],
            [torch.ones(1, dtype=torch.bool, device=device)],
            tok.input_ids.to(device),
            tok.attention_mask.bool().to(device),
            zero[:, 0],
            zero,
            noise=zero,
            time=torch.ones(1, device=device),
        )
    finally:
        hook.remove()
    return features[0][0, 0].clone()


def teacher(robot, start, goal):
    # Grid search sees training starts only.
    valid = []
    for angle in range(36, 121, 2):
        result = p.push.trial(robot, start, angle / 100)
        if result["upright"] and result["contact"]:
            valid.append((abs(result["distance_m"] - goal), angle / 100))
    error, label = min(valid)
    if error > 0.02:
        raise ValueError("Teacher failed")
    return label


def update(x, y, prior):
    # Solve ridge regression on the residual from the pretrained row.
    x, y, prior = x.double(), y.double(), prior.double()
    gram = x @ x.T
    penalty = 1e-5 * gram.diagonal().mean()
    residual = y - x @ prior
    dual = torch.linalg.solve(
        gram + penalty * torch.eye(len(x), device=x.device, dtype=x.dtype), residual
    )
    return (prior + x.T @ dual).float()


def run(cache, out, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No GPU allocated")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = backbone(cache, device)
    robot = p.mj.MjModel.from_xml_string(p.scene())
    out.mkdir(parents=True, exist_ok=False)
    data = []
    with p.mj.Renderer(robot, 240, 320) as renderer:
        for start in TRAIN + TEST:
            rgb = p.capture(robot, renderer, start / 100)
            for cm in GOALS:
                feature = encode(model, rgb, f"Push the orange block {cm} cm", device)
                data.append((start, cm, feature))
            print("Encoded", start, flush=True)
    x = torch.stack([r[2] for r in data])
    x = torch.cat([x, torch.ones(len(x), 1, device=device)], 1)
    head = model.action_out_proj
    prior = torch.cat([head.weight[0], head.bias[:1]])
    labels = [teacher(robot, s / 100, g / 100) for s, g, _ in data if s in TRAIN]
    y = -(torch.tensor(labels, device=device) - 0.7) / 0.4
    n = len(labels)
    fitted = update(x[:n], y, prior)
    save_file({"row": fitted.cpu()}, out / "shoulder.safetensors")
    loaded = load_file(out / "shoulder.safetensors")["row"].to(device)
    results = {}
    for name, row in (("before", prior), ("after", loaded)):
        with torch.no_grad():
            head.weight[0].copy_(row[:-1])
            head.bias[0].copy_(row[-1])
            angles = (0.7 - 0.4 * head(x[:, :-1])[:, 0]).clamp(0.36, 1.2).tolist()
        trials = []
        for (start, cm, _), a in zip(data[n:], angles[n:], strict=True):
            r = p.push.trial(robot, start / 100, a)
            error = abs(100 * r["distance_m"] - cm)
            trials.append(
                dict(
                    start=start,
                    goal=cm,
                    angle=a,
                    error_cm=error,
                    hit=bool(r["contact"] and r["upright"] and error <= 2),
                )
            )
        results[name] = dict(
            hits=sum(t["hit"] for t in trials),
            mae_cm=float(np.mean([t["error_cm"] for t in trials])),
            trials=trials,
        )
        print(name, results[name]["hits"], results[name]["mae_cm"], flush=True)
    report = dict(
        checkpoint=BASE,
        sha256=SHA,
        device=device,
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        train=n,
        test=len(data) - n,
        updated_parameters=len(fitted),
        delta_norm=float((prior - loaded).norm()),
        results=results,
        labels=labels,
        torch=torch.__version__,
    )
    atomic_json(out / "metrics.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("results", "labels")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.out, args.device)
