"""Portable simulation-first continual learning lab. Run with python simlab/lab.py --help."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

L = np.array([0.60, 0.45], dtype=np.float32)
COLORS = np.eye(3, dtype=np.uint8) * 255
TASKS = ("red", "green", "blue")
SIZE = 96
LIMITS = np.array([[-1.2, 1.2], [0.35, 2.45]], dtype=np.float32)


def fk(q):
    q = np.asarray(q)
    return np.stack((L[0]*np.cos(q[..., 0])+L[1]*np.cos(q.sum(axis=-1)),
                     L[0]*np.sin(q[..., 0])+L[1]*np.sin(q.sum(axis=-1))), axis=-1)


def ik(xy):
    x, y = np.moveaxis(np.asarray(xy), -1, 0)
    elbow = np.arccos(np.clip((x*x+y*y-np.sum(L*L))/(2*np.prod(L)), -1, 1))
    shoulder = np.arctan2(y, x)-np.arctan2(L[1]*np.sin(elbow), L[0]+L[1]*np.cos(elbow))
    return np.stack((shoulder, elbow), axis=-1)


def camera(targets):
    image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    for i, point in enumerate(targets):
        px, py = np.rint((point + 1.2) / 2.4 * (SIZE-1)).astype(int)
        image[max(0, py-1):py+2, max(0, px-1):px+2] = COLORS[i]
    return image


def observation(image, task):
    # Deterministic image encoder: isolate the language-selected color and extract its centroid.
    mask = np.all(image == COLORS[task], axis=2)
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("Target not visible")
    xy = np.array([x.mean(), y.mean()], dtype=np.float32) / (SIZE-1) * 2.4 - 1.2
    return np.concatenate([xy, np.eye(3, dtype=np.float32)[task]])


def scene(rng):
    # Disjoint shoulder intervals keep all three markers visible and create task distributions.
    q = np.stack([rng.uniform(-1.0, -0.55, 1), rng.uniform(-0.15, 0.15, 1),
                  rng.uniform(.60, .95, 1)]).reshape(3)
    elbow = rng.uniform(.65, 1.85, 3)
    poses = np.column_stack([q, elbow]).astype(np.float32)
    return fk(poses), poses


def dataset(seed, task, n):
    rng = np.random.default_rng(seed)
    xs, ys, goals = [], [], []
    while len(xs) < n:
        targets, poses = scene(rng)
        try:
            x = observation(camera(targets), task)
        except ValueError:
            continue
        xs.append(x)
        ys.append(poses[task])
        goals.append(targets[task])
    return np.asarray(xs), np.asarray(ys), np.asarray(goals)


class Arm:
    """Two-joint kinematic reaching sandbox: no collisions, gravity, or walking."""
    def __init__(self):
        self.q = np.array([0., 1.2], dtype=np.float32)

    def step(self, action):
        action = np.clip(action, LIMITS[:, 0], LIMITS[:, 1])
        self.q += np.clip(action-self.q, -.08, .08)
        return fk(self.q)


class Model:
    """Small tanh MLP. Same explicit gradients on NumPy CPU and optional Torch CPU/CUDA."""
    def __init__(self, seed, device="numpy"):
        self.device = device
        self.torch = None
        if device != "numpy":
            import torch
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable: choose --device numpy or cpu")
            self.torch = torch
        rng = np.random.default_rng(seed)
        self.params = [self.arr(rng.normal(0, .35, (5, 48))), self.arr(np.zeros(48)),
                       self.arr(rng.normal(0, .15, (48, 2))), self.arr(np.zeros(2))]
        self.m = [p*0 for p in self.params]
        self.v = [p*0 for p in self.params]
        self.steps = 0

    def arr(self, a):
        a = np.asarray(a, dtype=np.float32)
        return self.torch.as_tensor(a, device=self.device).clone() if self.torch else a.copy()

    def numpy(self, a):
        return a.detach().cpu().numpy() if self.torch else a

    def predict(self, x):
        a, b, c, d = self.params
        return self.numpy((self.arr(x) @ a + b).tanh() @ c + d if self.torch
                          else np.tanh(self.arr(x) @ a + b) @ c + d)

    def update(self, x, y):
        x, y = self.arr(x), self.arr(y)
        a, b, c, d = self.params
        h = (x @ a+b).tanh() if self.torch else np.tanh(x @ a+b)
        pred = h @ c+d
        delta = (pred-y) * (2 / pred.shape[0] / pred.shape[1])
        dh = (delta @ c.T)*(1-h*h)
        grads = [x.T @ dh, dh.sum(0), h.T @ delta, delta.sum(0)]
        self.steps += 1
        for i, g in enumerate(grads):
            self.m[i] = .9*self.m[i]+.1*g
            self.v[i] = .999*self.v[i]+.001*g*g
            m = self.m[i]/(1-.9**self.steps)
            v = self.v[i]/(1-.999**self.steps)
            self.params[i] -= .004*m/(v**.5+1e-8)
        return float(self.numpy(((pred-y)**2).mean()))

    def save(self, path, meta):
        state = {"meta": np.array(json.dumps(meta)), "steps": np.array(self.steps)}
        for name in ("params", "m", "v"):
            for i, v in enumerate(getattr(self, name)):
                state[f"{name}{i}"] = self.numpy(v)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez(file, **state)
            file.flush()
            os.fsync(file.fileno())
        replace_file(tmp, path)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            for name in ("params", "m", "v"):
                setattr(self, name, [self.arr(data[f"{name}{i}"]) for i in range(4)])
            self.steps = int(data["steps"])
            return json.loads(str(data["meta"]))


def evaluate(model, seed, n=64):
    results = []
    for task in range(3):
        x, _, goals = dataset(seed+task, task, n)
        predictions = model.predict(x)
        errors = []
        for action, goal in zip(predictions, goals):
            arm = Arm()
            for _ in range(60):
                reached = arm.step(action)
            errors.append(float(np.linalg.norm(reached-goal)))
        results.append({"task": TASKS[task], "success": float(np.mean(np.array(errors)<.10)),
                        "mean_error_m": float(np.mean(errors)), "episodes": n})
    return results


def replace_file(tmp, path):
    # Windows readers may briefly lock a newly written checkpoint.
    for attempt in range(7):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 6:
                raise
            time.sleep(0.01 * 2**attempt)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    replace_file(tmp, path)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def code_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train(output, strategy, seed, epochs, samples, device, interrupt_after=None, resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output/"checkpoint.npz"
    config = {"strategy": strategy, "seed": seed, "epochs": epochs, "samples": samples,
              "code_hash": code_hash(), "device": device, "replay_limit_per_task": 128}
    # Backend is recorded, but a checkpoint can be restored on a different device.
    identity = digest({k:v for k,v in config.items() if k != "device"})
    model = Model(seed, device)
    history, start = [], 0
    if resume:
        meta = model.load(checkpoint)
        if meta["identity"] != identity:
            raise ValueError("Checkpoint does not match training config or code")
        history, start = meta["history"], meta["next_epoch"]
    elif checkpoint.exists():
        raise FileExistsError("Run exists; use --resume or a new output directory")
    atomic_json(output/"manifest.json", {"config": config, "identity": identity,
                "git_sha": git_sha(), "python": sys.version, "numpy": np.__version__,
                "platform": platform.platform()})
    train_sets = [dataset(seed*100+1000+i, i, samples)[:2] for i in range(3)]
    data_digest = hashlib.sha256(b"".join(v.tobytes() for pair in train_sets for v in pair)).hexdigest()
    began = time.monotonic()
    for epoch in range(start, epochs*3):
        stage = epoch//epochs
        rng = np.random.default_rng(seed*100000+epoch)
        x, y = train_sets[stage]
        if strategy == "replay" and stage:
            extras = []
            for old in range(stage):
                oldx, oldy = train_sets[old]
                # Fixed, bounded replay selection per task; persisted implicitly via data seed.
                selected = np.random.default_rng(seed*1000+old).choice(len(oldx),
                              min(128, len(oldx)), replace=False)
                extras.append((oldx[selected], oldy[selected]))
            x = np.concatenate([x]+[e[0] for e in extras])
            y = np.concatenate([y]+[e[1] for e in extras])
        order = rng.permutation(len(x))
        losses = [model.update(x[idx], y[idx]) for idx in np.array_split(order, max(1, len(order)//32))]
        entry = {"epoch": epoch+1, "stage": stage, "loss": float(np.mean(losses))}
        if (epoch+1)%epochs == 0:
            entry["evaluation"] = evaluate(model, seed+900000)
        history.append(entry)
        model.save(checkpoint, {"identity": identity, "history": history, "next_epoch": epoch+1})
        if interrupt_after is not None and epoch+1 >= interrupt_after:
            return False
    stages = [h["evaluation"] for h in history if "evaluation" in h]
    final = stages[-1]
    forgetting = np.mean([max(0.,max(stages[s][t]["success"] for s in range(t, 3))-
                                      final[t]["success"]) for t in range(3)])
    metrics = {"strategy": strategy, "seed": seed, "final_success": float(np.mean([r["success"] for r in final])),
               "forgetting": float(forgetting), "stage_evaluations": stages, "history": history,
               "dataset_sha256": data_digest, "last_invocation_seconds": time.monotonic()-began}
    atomic_json(output/"metrics.json", metrics)
    (output/"COMPLETE").write_text(identity+"\n", encoding="utf-8")
    return True


def compare(root, seeds, epochs, samples, device):
    root = Path(root)
    rows = []
    for seed in seeds:
        for strategy in ("sequential", "replay"):
            out = root/f"{strategy}-{seed}"
            train(out, strategy, seed, epochs, samples, device)
            m = json.loads((out/"metrics.json").read_text())
            rows.append({k:m[k] for k in ("strategy","seed","final_success","forgetting")})
    aggregates = {}
    for strategy in ("sequential","replay"):
        group = [r for r in rows if r["strategy"]==strategy]
        aggregates[strategy] = {k:float(np.mean([r[k] for r in group])) for k in ("final_success","forgetting")}
    summary = {"runs": rows, "means": aggregates}
    atomic_json(root/"summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train","compare"])
    parser.add_argument("--out", default="simlab-runs")
    parser.add_argument("--strategy", choices=["sequential","replay"], default="replay")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--device", choices=["numpy","cpu","cuda"], default="numpy")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--interrupt-after", type=int)
    args = parser.parse_args()
    if args.epochs < 1 or args.samples < 32 or args.seed < 0:
        parser.error("epochs >= 1, samples >= 32, seed >= 0 required")
    if args.command=="compare":
        if args.resume or args.interrupt_after:
            parser.error("resume and interruption are train-only")
        compare(args.out, [7,21,42], args.epochs, args.samples, args.device)
    elif not train(args.out, args.strategy, args.seed, args.epochs, args.samples,
                   args.device, args.interrupt_after, args.resume):
        sys.exit(75)


if __name__ == "__main__":
    main()
