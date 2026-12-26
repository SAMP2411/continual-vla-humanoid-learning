"""Model release and optional experiment tracking."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from lab import Model, atomic_json, evaluate, code_hash


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def promote(run, registry, minimum=.85, max_forgetting=.15):
    run, registry = Path(run), Path(registry)
    manifest = json.loads((run/"manifest.json").read_text())
    metrics = json.loads((run/"metrics.json").read_text())
    if (run/"COMPLETE").read_text().strip() != manifest["identity"]:
        raise ValueError("Incomplete or inconsistent run")
    model = Model(0)
    meta = model.load(run/"checkpoint.npz")
    if meta["identity"] != manifest["identity"] or manifest["config"]["code_hash"] != code_hash():
        raise ValueError("Checkpoint or source mismatch")
    if meta["next_epoch"] != 3*manifest["config"]["epochs"]:
        raise ValueError("Incomplete checkpoint")
    heldout = evaluate(model, manifest["config"]["seed"]+1800000, n=96)
    # Each task must pass, not just average performance.
    if min(r["success"] for r in heldout) < minimum or metrics["forgetting"] > max_forgetting:
        raise ValueError(f"Quality gate failed: {heldout}, forgetting={metrics['forgetting']}")
    key = sha(run/"checkpoint.npz")
    registry.mkdir(parents=True, exist_ok=True)
    release = registry/key
    if not release.exists():
        temp = Path(tempfile.mkdtemp(prefix=".release-", dir=registry))
        try:
            for name in ("checkpoint.npz","manifest.json","metrics.json"):
                shutil.copyfile(run/name,temp/name)
            atomic_json(temp/"release.json", {"sha256": key, "heldout": heldout,
                       "min_task_success": minimum, "max_forgetting": max_forgetting})
            temp.rename(release)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    if sha(release/"checkpoint.npz") != key:
        raise ValueError("Registry checksum mismatch")
    atomic_json(registry/"active.json", {"model":key})
    return heldout


def rollback(registry, key):
    registry = Path(registry)
    if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Expected SHA-256 model identifier")
    release = registry/key
    if not (release/"release.json").is_file() or sha(release/"checkpoint.npz") != key:
        raise ValueError("Unverified release")
    atomic_json(registry/"active.json", {"model":key})


def track(root):
    # Local MLflow optional. Never create remote resources or send metrics by default.
    import mlflow
    for metrics_path in sorted(Path(root).glob("*/metrics.json")):
        run = metrics_path.parent
        m = json.loads(metrics_path.read_text())
        cfg = json.loads((run/"manifest.json").read_text())
        if not (run/"COMPLETE").exists():
            continue
        with mlflow.start_run(run_name=run.name):
            mlflow.log_params(cfg["config"])
            mlflow.log_metric("final_success", m["final_success"])
            mlflow.log_metric("forgetting", m["forgetting"])
            for h in m["history"]:
                mlflow.log_metric("loss", h["loss"], step=h["epoch"])
            mlflow.log_artifacts(str(run), artifact_path="run")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["promote","rollback","track"])
    p.add_argument("path")
    p.add_argument("--registry", default="simlab-registry")
    p.add_argument("--key")
    args = p.parse_args()
    if args.command=="promote":
        print(json.dumps(promote(args.path,args.registry), indent=2))
    elif args.command=="rollback":
        if not args.key:
            p.error("rollback requires --key")
        rollback(args.path,args.key)
    else:
        track(args.path)


if __name__ == "__main__":
    main()
