"""Fit independent finger outputs and retest the two trained arm proposals."""

import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from reach_train import evaluate


def fit(rank):
    raw = np.load(Path(__file__).with_name("roll_teacher.npz"))["examples"][:-10]
    # One GPU fits alternating joints. Both see the same training demonstration IDs.
    data = torch.as_tensor(raw, device="cuda", dtype=torch.float64).flatten(0, 1)
    g = data[:, 6]
    basis = torch.stack([torch.ones_like(g), g, g * torch.tanh(data[:, 7:9].sum(1) / 4)], 1)
    y = data[:, 16 + rank :: 2]
    w = torch.linalg.solve(basis.T @ basis + 0.001 * torch.eye(3, device="cuda"), basis.T @ y)
    both = [torch.empty_like(w) for _ in range(2)]
    dist.all_gather(both, w.contiguous())
    weights = torch.stack(both, 2).reshape(3, 6).cpu().numpy()
    if rank == 0:
        np.save("pinch.npy", weights)
    return weights


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2
    weights = fit(rank)
    dist.destroy_process_group()
    evaluate(rank, weights)
