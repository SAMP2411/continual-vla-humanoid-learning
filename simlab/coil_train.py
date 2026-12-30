"""Run via torchrun --standalone --nproc_per_node=2 simlab/coil_train.py."""

import copy
import io
import json
import os
import zipfile
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoProcessor, SiglipModel

MODEL = "google/siglip-so400m-patch14-384"
REV = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
TASKS = ["place syringe", "place catheter"]
TICKS = (800, 1200, 1600, 2000, 2200)
ROOT = Path(__file__).parent


class Policy(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.pool = copy.deepcopy(base.vision_model.head).float().requires_grad_(True)
        size = base.config.vision_config.hidden_size + base.text_model.head.out_features
        self.actions = nn.Sequential(
            nn.LayerNorm(size), nn.Linear(size, 128), nn.GELU(), nn.Linear(128, 3)
        )

    def forward(self, v, t):
        return self.actions(torch.cat([self.pool(v.float()), t.float()], dim=-1))


def train():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2 and "T4" in torch.cuda.get_device_name(rank)
    torch.manual_seed(42)
    device = torch.device("cuda", rank)
    print(rank, torch.cuda.get_device_name(rank), flush=True)
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    base = (
        SiglipModel.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float16)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    print("parameters", sum(x.numel() for x in base.parameters()), flush=True)
    policy = DDP(Policy(base).to(device), device_ids=[rank])

    @torch.no_grad()
    def encode(images, tasks):
        b = proc(images=images, text=tasks, padding="max_length", return_tensors="pt")
        return (
            base.vision_model(b.pixel_values.to(device, torch.float16)).last_hidden_state,
            base.text_model(input_ids=b.input_ids.to(device)).pooler_output,
        )

    with zipfile.ZipFile(ROOT / "coil_data.zip") as archive:
        files = sorted(x for x in archive.namelist() if x.endswith("data.json"))
        rows = []
        for file in files:
            episode = json.loads(archive.read(file))["rows"]
            for i, row in enumerate(episode):
                if row["tick"] not in TICKS:
                    continue
                future = episode[i + 2]
                assert future["task"] == row["task"]
                action = TASKS.index(row["task"]) if future["grip"] > 0.5 else 2
                with archive.open(file.replace("data.json", row["image"])) as f:
                    rows.append((Image.open(f).convert("RGB"), row["task"], action))
    assert len(files) >= 4

    def cache(data):
        v, t = [], []
        for i in range(0, len(data), 4):
            a, b, _ = zip(*data[i : i + 4])
            h, lang = encode(list(a), list(b))
            v.append(h)
            t.append(lang)
        return torch.cat(v), torch.cat(t), torch.tensor([x[2] for x in data], device=device)

    v, t, y = cache(rows[:-10][rank::2])
    vv, tt, yy = cache(rows[-10:])
    opt = torch.optim.AdamW(
        [
            dict(params=policy.module.pool.parameters(), lr=1e-5),
            dict(params=policy.module.actions.parameters(), lr=0.001),
        ]
    )
    for epoch in range(10):
        for ids in torch.randperm(len(y), device=device).split(5):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(policy(v[ids], t[ids]), y[ids])
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = (policy(vv, tt).argmax(1) == yy).float().mean().item()
        print(rank, epoch, float(loss.detach()), acc, flush=True)
    if rank == 0:
        torch.save(policy.module.state_dict(), "grip.pt")
        Path("validation.json").write_text(json.dumps(dict(validation=files[-1], accuracy=acc)))
        print("Checkpoint written", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def evaluate(raw=False, fused=False):
    device = torch.device("cuda", 0)
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    base = (
        SiglipModel.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float16)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    net = Policy(base).to(device).eval()

    @torch.no_grad()
    def encode(images, tasks):
        b = proc(images=images, text=tasks, padding="max_length", return_tensors="pt")
        return (
            base.vision_model(b.pixel_values.to(device, torch.float16)).last_hidden_state,
            base.text_model(input_ids=b.input_ids.to(device)).pooler_output,
        )

    net.load_state_dict(torch.load("grip.pt", weights_only=True))
    from g1_coil import run

    report = dict(**json.loads(Path("validation.json").read_text()), episodes=[])
    for seed in [2027, 2028] if raw else [2027, 2028, 3031, 3032]:
        actions = []

        def predict(a, tick, r, d):
            r.update_scene(d, camera="left")
            img = Image.fromarray(r.render()).resize((320, 240))
            if not raw:
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=91)
                buffer.seek(0)
                img = Image.open(buffer).convert("RGB")
            with torch.no_grad():
                label = int(net(*encode([img], [TASKS[a]])).argmax(1))
            actions.append(label)
            return label

        if fused:
            from fusion import benchmark

            return benchmark(predict)

        try:
            stats = run(seed, policy=predict)[2]
        except RuntimeError as err:
            stats = dict(success=False, error=str(err))
        report["episodes"].append(dict(seed=seed, actions=actions, stats=stats))
        Path("raw.json" if raw else "evaluation.json").write_text(json.dumps(report, indent=2))
        print(report, flush=True)


if __name__ == "__main__":
    import sys

    if "--eval" in sys.argv:
        evaluate("--raw" in sys.argv, "--fusion" in sys.argv)
    else:
        train()
