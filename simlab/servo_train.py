"""Dual-T4 imitation learning of 13 continuous tactile servo corrections."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def train():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2 and "T4" in torch.cuda.get_device_name(rank)
    torch.manual_seed(2026)
    data = np.load(Path(__file__).with_name("servo.npz"))
    seeds = data["seeds"]
    assert len(set(seeds)) == len(seeds) >= 200
    rows = torch.from_numpy(data["data"]).cuda()
    training = rows[seeds % 10 < 8].flatten(0, 1)
    valid = rows[seeds % 10 >= 8].flatten(0, 1)
    mu = training[:, :29].mean(0)
    sigma = training[:, :29].std(0).clamp_min(0.001)
    scale = training[:, 42:].std(0).clamp_min(0.00005)
    x = (training[:, :29] - mu) / sigma
    y = training[:, 42:] / scale
    model = DDP(
        nn.Sequential(
            nn.Linear(29, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 13)
        ).cuda(),
        device_ids=[rank],
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    print("worker", rank, torch.cuda.get_device_name(rank), len(x), len(valid), flush=True)
    for epoch in range(60):
        # Both processes use the same permutation and take disjoint halves.
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(epoch))[
            rank::2
        ].cuda()
        for ids in order.split(512):
            opt.zero_grad()
            loss = (model(x[ids]) - y[ids]).square().mean()
            loss.backward()
            opt.step()
        if epoch % 10 == 9:
            print(rank, epoch + 1, loss.item(), flush=True)
    if rank == 0:
        net = model.module.eval()
        with torch.no_grad():

            def error(features):
                pred = net((features - mu) / sigma) * scale
                return float((pred - valid[:, 42:]).abs().mean() * 1000)

            masked = valid[:, :29].clone()
            masked[:, -2:] = 0
            stats = dict(
                train=len(training),
                validation=len(valid),
                mae_mrad=error(valid[:, :29]),
                zero_touch_mrad=error(masked),
                zero_output_mrad=float(valid[:, 42:].abs().mean() * 1000),
            )
        print(stats, flush=True)
        weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        np.savez(
            "tactile.npz",
            **weights,
            mu=mu.cpu().numpy(),
            sigma=sigma.cpu().numpy(),
            scale=scale.cpu().numpy(),
        )
        Path("metrics.json").write_text(json.dumps(stats))
    dist.destroy_process_group()


if __name__ == "__main__":
    train()
