"""Dual-T4 ensemble for camera-guided G1 reaching and regrasp."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn


def train(rank):
    torch.manual_seed(110 + rank)
    gpu = torch.cuda.get_device_name()
    assert "T4" in gpu
    data = np.load(Path(__file__).with_name("roll_teacher.npz"))["examples"]
    assert len(data) > 30 and data.shape[1:] == (165, 22)
    samples = torch.as_tensor(data, device="cuda")
    train = samples[:-10].flatten(0, 1)
    val = samples[-10:].flatten(0, 1)
    mu = train.mean(0)
    sd = train.std(0).clamp_min(0.001)
    x, y = ((train - mu) / sd).split([9, 13], 1)
    vx, vy = ((val - mu) / sd).split([9, 13], 1)
    model = nn.Sequential(
        nn.Linear(9, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 13)
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500, eta_min=0.00003)
    print("TRAIN", rank, gpu, len(train), len(val), flush=True)
    for epoch in range(500):
        for ids in torch.randperm(len(x), device="cuda").split(1024):
            loss = (model(x[ids]) - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        decay.step()
    with torch.no_grad():
        err = (model(vx) - vy).abs() * sd[9:] * 1000
        assert torch.isfinite(err).all()
        print("MAE", rank, float(err[:, :7].mean()), float(err[:, 7:].mean()), flush=True)
    np.savez(
        f"reach{rank}.npz",
        mu=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
    )


def network(w):
    def predict(x):
        z = ((x - w["mu"][:9]) / w["sd"][:9]).astype(np.float32)
        for i in [0, 2, 4]:
            z = w[f"{i}.weight"] @ z + w[f"{i}.bias"]
            if i != 4:
                z = z / (1 + np.exp(-np.clip(z, -50, 50)))
        return z * w["sd"][9:] + w["mu"][9:]

    return predict


def evaluate(rank, pinch=None):
    from long_roll import control, locate, roll, start

    nets = [network(dict(np.load(f"reach{i}.npz"))) for i in range(2)]

    def predict(x):
        proposal = (nets[0](x) + nets[1](x)) * 0.5
        if pinch is not None:
            proposal[7:] = np.array([1.0, x[6], x[6] * np.tanh(x[7:].sum() / 4)]) @ pinch
        return proposal

    env = start()
    m, d = env[:2]
    rows = []
    for seed in range(20000 + rank, 24000, 2):
        rng = np.random.default_rng(seed)
        speed = (1 if rank == 0 else -1) * rng.uniform(0.40, 1.05)
        damping = rng.uniform(0.055, 0.16)
        friction = rng.uniform(1.18, 1.62)
        for name in ("thumb", "index"):
            m.geom(name).friction[0] = friction
        trace = roll(env, speed, damping)
        dx = float(trace[-1, 0] * 1000)
        ms = int(trace[:, 3].sum() * 10)
        if not (25 <= abs(dx) <= 100 and ms >= 50 and dx * speed > 0):
            continue
        p = locate(m, d)
        row = dict(
            seed=seed,
            dx=dx,
            rolling_ms=ms,
            speed=speed,
            damping=damping,
            friction=friction,
            success=False,
        )
        if p is not None:
            row["pose_error_mm"] = float(np.linalg.norm(d.body("syringe").xpos - p) * 1000)
            s = control(env, p, predict, stabilize=pinch is not None)
            row.update(
                **s,
                success=bool(
                    s["held"] >= 200 and s["lift"] > 75 and s["peak"] < 10 and d.qpos[2] > 0.68
                ),
            )
        rows.append(row)
        if len(rows) % 20 == 0:
            Path(f"trials{rank}.json" if pinch is None else f"stable{rank}.json").write_text(
                json.dumps(rows, indent=2)
            )
            print("PROGRESS", rank, len(rows), sum(r["success"] for r in rows), seed, flush=True)
        if len(rows) == 120:
            break
    assert len(rows) == 120


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2
    train(rank)
    dist.barrier(device_ids=[rank])
    dist.destroy_process_group()
    evaluate(rank)
