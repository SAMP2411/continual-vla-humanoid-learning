"""Train an absolute 13-joint grasp and lift readout on synchronized demonstrations."""

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from joint import MODEL, REV, ROOT, TASKS, AutoProcessor, Image, Joint, inputs
from torch.nn.functional import normalize

START = 875
END = 1425


def backbone():
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    net = Joint().cuda().eval()
    state = torch.load("joint.pt", map_location="cpu", weights_only=True)
    assert set(state) == {k for k, p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(state, strict=False)

    @torch.no_grad()
    def encode(images, tasks):
        x, t, _, _ = inputs(proc, [(im, s, [0, 0], 0) for im, s in zip(images, tasks)])
        v = net.base.vision_model(x.half()).pooler_output.float()
        language = net.base.text_model(input_ids=t).pooler_output.float()
        return normalize(v), normalize(language)

    return encode


def features(rgb, text, force, anchor):
    # A linear kernel on each modality, including a constant feature.
    return torch.cat(
        [
            rgb * 0.4,
            text * 4,
            torch.log1p(force.clamp_min(0)) * 0.06,
            anchor[:, :7] * 2,
            torch.ones_like(force[:, :1]),
        ],
        dim=-1,
    )


def train():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2 and "T4" in torch.cuda.get_device_name()
    encode = backbone()
    with zipfile.ZipFile(ROOT / "direct.zip") as z:
        seeds = sorted(int(n.split("/")[0]) for n in z.namelist() if n.endswith("rows.npy"))
        assert len(seeds) >= 6
        data = []
        for seed in seeds[rank::2]:
            rows = np.load(io.BytesIO(z.read(f"{seed}/rows.npy"))).reshape(2, 150, 30)
            for a in range(2):
                images = [
                    Image.open(io.BytesIO(z.read(f"{seed}/{a}_{j}.jpg"))).convert("RGB")
                    for j in range(800, 1500, 100)
                ]
                v, t = encode(images, [TASKS[a]] * len(images))
                data.append((seed, a, rows[a], v.cpu().numpy(), t.cpu().numpy()))
        print("ENCODED", rank, torch.cuda.get_device_name(), seeds[rank::2], flush=True)
    shards = [None, None]
    dist.all_gather_object(shards, data)
    records = sorted(shards[0] + shards[1], key=lambda r: r[:2])
    _, _, rows, v, t = zip(*records)
    rows, v, t = [
        torch.tensor(np.stack(arr), device="cuda", dtype=torch.float32) for arr in (rows, v, t)
    ]
    # Split complete layouts. Each GPU fits alternating 10 ms output layers.
    steps = torch.arange((START - 800) // 5 + rank, (END - 800) // 5, 2, device="cuda")
    anchor = rows[:, (START - 800) // 5, 4:17]
    x = torch.stack(
        [features(v[:, i // 20], t[:, i // 20], rows[:, i, 2:4], anchor) for i in steps]
    )
    y = rows[:, steps, 17:].transpose(0, 1) - anchor
    # Dual ridge with a separate intercept. Solve in float64 to preserve small angles.
    X, Y = x[:, :-4].double(), y[:, :-4].double()
    xm, ym = X.mean(1, keepdim=True), Y.mean(1, keepdim=True)
    X, Y = X - xm, Y - ym
    xt = X.transpose(1, 2)
    w = xt @ torch.linalg.solve(X @ xt + 0.0001 * torch.eye(X.shape[1], device="cuda"), Y)
    b = ym - xm @ w
    pred = x[:, -4:].double() @ w + b
    err = 1000 * (pred - y[:, -4:]).abs().mean((0, 1))
    dist.all_reduce(err)
    # Sensitivity on the held-out layouts, keeping pose and phase unchanged.
    for name, cols in [
        ("vision", slice(0, v.shape[-1])),
        ("language", slice(v.shape[-1], -10)),
        ("touch", slice(-10, -8)),
    ]:
        masked = x[:, -4:].double().clone()
        masked[:, :, cols] = xm[:, :, cols]
        change = 1000 * (masked @ w + b - pred).abs().mean()
        dist.all_reduce(change)
        if rank == 0:
            print("MASK_CHANGE_MRAD", name, float(change / 2), flush=True)
    print("FIT", rank, len(steps), "layers", flush=True)
    params = torch.cat([w, b], dim=1).float().contiguous()
    parts = [torch.empty_like(params) for _ in range(2)]
    dist.all_gather(parts, params)
    if rank == 0:
        model = torch.stack(parts, 1).flatten(0, 1).cpu()
        assert torch.isfinite(model).all()
        torch.save(model, "direct.pt")
        print(
            "VALID",
            seeds[:-2],
            seeds[-2:],
            float(err[:7].mean() / 2),
            float(err[7:].mean() / 2),
            flush=True,
        )
    dist.destroy_process_group()


def evaluate():
    from g1_coil import run
    from rolling import Roll
    from servo_data import columns

    encode = backbone()
    weights = torch.load("direct.pt", map_location="cuda", weights_only=True)
    reports = []
    for seed, speed in [
        (6501, 0.38),
        (6502, -0.38),
        (6503, 0.65),
        (6504, -0.65),
        (6510, -0.12),
        (6511, 0.22),
    ]:
        trial = Roll(speed)
        history = []
        cache = {}

        def camera(a, tick, r, d, *args):
            if 800 <= tick < END:
                r.update_scene(d, camera="left")
                buf = io.BytesIO()
                Image.fromarray(r.render()).resize((320, 240)).save(buf, format="JPEG", quality=91)
                cache["vt"] = encode([Image.open(buf).convert("RGB")], [TASKS[a]])

        def control(m, d, a, tick, target):
            if START <= tick < END:
                ids = columns(m)
                if tick == START:
                    q = d.qpos[m.jnt_qposadr[m.actuator_trnid[ids, 0]]]
                    cache["anchor"] = torch.tensor(q, device="cuda", dtype=torch.float32)[None]
                force = [float(d.sensor(k).data[0]) for k in ("thumb", "index")]
                f = torch.tensor([force], device="cuda")
                anchor = cache["anchor"]
                w = weights[(tick - START) // 5]
                x = features(*cache["vt"], f, anchor)
                # No access to the scripted target on the right hand side.
                cmd = (anchor + x @ w[:-1] + w[-1]).cpu().numpy()[0]
                if not np.isfinite(cmd).all():
                    raise RuntimeError("Nonfinite action")
                target[ids] = cmd
                history.append([a, tick, *force, *cmd.tolist()])

        try:
            stats = run(seed, hook=camera, servo=control, trial=trial)[2]
        except RuntimeError as err:
            stats = dict(success=False, error=str(err))
        report = dict(
            seed=seed,
            speed=speed,
            commands=len(history),
            **trial.metrics(),
            **trial.summary(stats),
            stats=stats,
        )
        print("DIRECT", json.dumps(report), flush=True)
        reports.append(dict(report, track=trial.track, history=history))
        Path("tracking_results.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    evaluate() if "--eval" in sys.argv else train()
