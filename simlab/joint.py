"""Joint action-loss training through SigLIP vision/text adapters and live touch."""

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import torch
import torch.distributed as dist
from coil_train import MODEL, REV, ROOT, TASKS, TICKS, AutoProcessor, Image, SiglipModel
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 8, bias=False)
        self.up = nn.Linear(8, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x.float())).to(x.dtype)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = SiglipModel.from_pretrained(
            MODEL, revision=REV, torch_dtype=torch.float16
        ).requires_grad_(False)
        for tower in [self.base.vision_model, self.base.text_model]:
            for layer in tower.encoder.layers[-2:]:
                attn = layer.self_attn
                attn.q_proj = Adapter(attn.q_proj)
                attn.v_proj = Adapter(attn.v_proj)
        size = self.base.config.vision_config.hidden_size + self.base.text_model.head.out_features
        self.norm = nn.LayerNorm(size)
        self.actions = nn.Sequential(nn.Linear(size + 16, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, x, t, f):
        v = self.base.vision_model(x.half()).pooler_output
        language = self.base.text_model(input_ids=t).pooler_output
        z = self.norm(torch.cat([v, language], 1).float())
        return self.actions(torch.cat([z, torch.log1p(f.clamp_min(0)).repeat(1, 8)], 1))


def inputs(proc, rows):
    images, tasks, touch, labels = zip(*rows)
    b = proc(images=list(images), text=list(tasks), padding="max_length", return_tensors="pt")
    return [
        v.cuda()
        for v in (
            b.pixel_values,
            b.input_ids,
            torch.tensor(touch, dtype=torch.float),
            torch.tensor(labels),
        )
    ]


def train(proc):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2 and "T4" in torch.cuda.get_device_name()
    torch.manual_seed(42)
    net = Joint().cuda()
    model = DDP(net, device_ids=[rank])
    params = {k: p for k, p in net.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(
        [
            dict(params=[p for k, p in params.items() if k.startswith("base.")], lr=0.00012),
            dict(params=[p for k, p in params.items() if not k.startswith("base.")], lr=0.001),
        ]
    )
    rows = []
    with zipfile.ZipFile(ROOT / "coil_data.zip") as archive:
        for file in sorted(x for x in archive.namelist() if x.endswith("data.json")):
            episode = json.loads(archive.read(file))["rows"]
            for i, row in enumerate(episode):
                if row["tick"] in TICKS:
                    label = TASKS.index(row["task"]) if episode[i + 2]["grip"] > 0.5 else 2
                    img = Image.open(
                        io.BytesIO(archive.read(file.replace("data.json", row["image"])))
                    ).convert("RGB")
                    rows.append((img, row["task"], row["touch"], label))
    x, t, f, y = inputs(proc, rows[:-10][rank::2])
    vx, vt, vf, vy = inputs(proc, rows[-10:])
    print(
        "JOINT",
        rank,
        torch.cuda.get_device_name(),
        len(y),
        sum(p.numel() for p in params.values()),
        flush=True,
    )
    best = -1
    for epoch in range(16):
        for ids in torch.randperm(len(y), device="cuda").split(4):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x[ids], t[ids], f[ids]), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            if epoch == 0:
                for tower in ("vision_model", "text_model"):
                    g = sum(p.grad.abs().sum().item() for k, p in params.items() if tower in k)
                    assert g > 0
                    print(rank, tower, "gradient", g, flush=True)
            opt.step()
        with torch.no_grad():
            scores = torch.cat(
                [net(vx[i : i + 2], vt[i : i + 2], vf[i : i + 2]) for i in range(0, 10, 2)]
            )
            acc = (scores.argmax(1) == vy).sum().item()
            val = nn.functional.cross_entropy(scores, vy).item()
            if rank == 0:
                print("EPOCH", epoch + 1, acc, val, flush=True)
                if acc - val * 0.01 > best:
                    best = acc - val * 0.01
                    torch.save({k: p.detach().cpu() for k, p in params.items()}, "joint.pt")
                    Path("selection.json").write_text(json.dumps([epoch + 1, acc, val]))
    dist.barrier()
    dist.destroy_process_group()


def evaluate(proc):
    from drop import Trial
    from fusion import Hybrid
    from g1_coil import run
    from servo_eval import load

    net = Joint().cuda().eval()
    state = torch.load("joint.pt", map_location="cpu", weights_only=True)
    assert set(state) == {k for k, p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(state, strict=False)

    @torch.no_grad()
    def predict(a, tick, r, d):
        r.update_scene(d, camera="left")
        buf = io.BytesIO()
        Image.fromarray(r.render()).resize((320, 240)).save(buf, format="JPEG", quality=91)
        force = [float(d.sensor(k).data[0]) for k in ("thumb", "index")]
        x, t, f, _ = inputs(proc, [(Image.open(buf).convert("RGB"), TASKS[a], force, 0)])
        return int(net(x, t, f).argmax(1))

    results = []
    guard = "--guard" in sys.argv
    cases = [(5100, 0), (5101, 1), (5142, None), (5143, 0), (5144, 1)]
    for seed, fault in cases:
        trial = Trial(fault, guard)
        agent = Hybrid(predict, load("tactile.npz"))
        try:
            stats = run(seed, trial=trial, policy=agent.decide, servo=agent.control)[2]
        except RuntimeError as err:
            stats = dict(success=False, error=str(err))
        report = trial.summary(stats)
        row = dict(seed=seed, **report, actions=agent.events, stats=stats)
        print("DROP", json.dumps(row), flush=True)
        results.append(dict(row, trace=trial.logs))
        Path("guard_results.json" if guard else "drop_results.json").write_text(
            json.dumps(results, indent=2)
        )


if __name__ == "__main__":
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    (evaluate if "--eval" in sys.argv else train)(proc)
