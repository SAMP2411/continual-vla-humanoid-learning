"""Resume the previous Kaggle joint.pt on two T4s, then distill a CPU action scorer."""

import io
import json
import os
import zipfile
from pathlib import Path

import torch
import torch.distributed as dist
from joint import MODEL, REV, AutoProcessor, Image, Joint, inputs
from recovery_policy import PROMPTS, checksum, contrast, features
from torch import nn
from torch.nn.parallel import DistributedDataParallel


class Recovery(Joint):
    def __init__(self, path):
        super().__init__()
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert set(state) == {k for k, p in self.named_parameters() if p.requires_grad}
        self.load_state_dict(state, strict=False)
        # Compare proposed lateral displacements with the observed center.
        self.proposal = nn.Linear(5, 3)

    def forward(self, x, t, f, a):
        return super().forward(x, t, f) + self.proposal(a)


def train():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2 and "T4" in torch.cuda.get_device_name()
    torch.manual_seed(710)
    (path,) = Path("/kaggle/input").rglob("joint.pt")
    model = Recovery(path).cuda()
    ddp = DistributedDataParallel(model, device_ids=[rank])
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    with zipfile.ZipFile("recovery_data.zip") as z:
        traces = json.loads(z.read("traces.json"))
        images = [Image.open(io.BytesIO(z.read(r["stem"] + ".jpg"))).convert("RGB") for r in traces]
    assert all(5000 <= r["seed"] < 5040 for r in traces)
    labels = [PROMPTS.index(r["prompt"]) if r["delivered"] else 2 for r in traces]
    assert set(labels) == {0, 1, 2}
    x, t, _, y = inputs(
        proc,
        [
            (im, r["prompt"], [0, 0], label)
            for im, r, label in zip(images, traces, labels, strict=True)
        ],
    )
    samples = torch.tensor([r["samples"] for r in traces], device="cuda")

    def proposal(r):
        u = r["shift_mm"] / 9
        dx = r["x_mm"] / 80
        return [dx, u, u * u, dx * u, abs(u)]

    a = torch.tensor([proposal(r) for r in traces], device="cuda", dtype=torch.float32)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(
        [
            {"params": [v for k, v in trainable.items() if k.startswith("base.")], "lr": 0.00006},
            {
                "params": [v for k, v in trainable.items() if k.startswith(("norm.", "actions."))],
                "lr": 0.0005,
            },
            {"params": model.proposal.parameters(), "lr": 0.06},
        ]
    )
    print(
        "RESUME",
        rank,
        torch.cuda.get_device_name(),
        str(path),
        torch.bincount(y).tolist(),
        flush=True,
    )
    for epoch, tick in enumerate([0, 95, 105, 130, 0, 100, 150, 0]):
        ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(410 + epoch))
        if len(ids) % 2:
            ids = torch.cat((ids, ids[:1]))
        local = ids[rank::2].cuda()
        total = torch.zeros(2, device="cuda")
        for idx in local.split(4):
            opt.zero_grad()
            logits = ddp(x[idx], t[idx], samples[idx, tick, :2], a[idx])
            loss = nn.functional.cross_entropy(logits, y[idx], label_smoothing=0.05)
            loss.backward()
            if epoch == 0 and total[1].item() == 0:
                grad = [
                    sum(p.grad.abs().sum().item() for k, p in trainable.items() if name in k)
                    for name in ("vision_model", "text_model", "proposal")
                ]
                assert min(grad) > 0
                print("GRAD", rank, grad, flush=True)
            nn.utils.clip_grad_norm_(list(trainable.values()), 1, error_if_nonfinite=True)
            opt.step()
            total[0] += loss.detach() * len(idx)
            total[1] += len(idx)
        dist.all_reduce(total)
        if rank == 0:
            print("TRAIN", epoch + 1, round((total[0] / total[1]).item(), 5), flush=True)

    # Fit the student to the teacher's soft action score and observed retry outcomes.
    model.eval()
    gram = torch.zeros((17, 17), dtype=torch.float64, device="cuda")
    rhs = torch.zeros(17, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        for i in range(rank, len(y), 2):
            r = traces[i]
            light = contrast(images[i])
            ticks = [0, 90, 95, 100, 105, 120, 140, 160]
            f = samples[i, ticks, :2]
            # Pool once per image and reuse the exact Joint readout across tactile samples.
            v = model.base.vision_model(x[i : i + 1].half()).pooler_output
            lang = model.base.text_model(input_ids=t[i : i + 1]).pooler_output
            z = model.norm(torch.cat([v, lang], 1).float()).expand(len(ticks), -1)
            logits = model.actions(
                torch.cat([z, torch.log1p(f.clamp_min(0)).repeat(1, 8)], 1)
            ) + model.proposal(a[i])
            prob = logits.softmax(1)[:, PROMPTS.index(r["prompt"])]
            target = 0.5 * prob + 0.5 * float(r["delivered"])
            design = torch.tensor(
                [
                    features(r["prompt"], r["x_mm"], light, r["shift_mm"], pair)
                    for pair in f.tolist()
                ],
                device="cuda",
                dtype=torch.float64,
            )
            gram += design.T @ design
            rhs += design.T @ target.double()
    dist.all_reduce(gram)
    dist.all_reduce(rhs)
    if rank == 0:
        w = torch.linalg.solve(gram + 2 * torch.eye(17, device="cuda", dtype=torch.float64), rhs)
        weights = [round(val, 8) for val in w.tolist()]
        data = dict(weights=weights, sha=checksum(weights))
        torch.save({k: p.detach().cpu() for k, p in trainable.items()}, "recovery.pt")
        Path("student.json").write_text(json.dumps(data, allow_nan=False))
        print("STUDENT", json.dumps(data), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    train()
