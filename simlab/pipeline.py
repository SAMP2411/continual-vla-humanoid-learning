"""One-command local orchestration: compare -> evaluate -> quality gate -> registry."""
import argparse
import json
from pathlib import Path
from lab import compare, atomic_json
from ops import promote


def run_pipeline(root, device="numpy", epochs=45, samples=512):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root/"pipeline.json"
    if state_path.exists():
        raise FileExistsError("Use a new pipeline directory")
    state = {"status":"running", "stages":[]}
    atomic_json(state_path,state)
    try:
        summary = compare(root/"runs", [7,21,42], epochs, samples, device)
        state["stages"].append({"name":"train_and_evaluate", "status":"complete"})
        atomic_json(state_path,state)
        # Predeclare the deployment candidate before running holdout evaluation.
        heldout = promote(root/"runs"/"replay-7",root/"registry")
        state["stages"].append({"name":"release_gate", "status":"complete", "heldout":heldout})
        state["status"]="complete"
        state["summary"]=summary["means"]
    except Exception as exc:
        state["status"]="failed"
        state["error"]=str(exc)
        raise
    finally:
        atomic_json(state_path,state)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="simlab-pipeline")
    p.add_argument("--device", choices=["numpy","cpu","cuda"], default="numpy")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--samples", type=int, default=512)
    a=p.parse_args()
    run_pipeline(a.out,a.device,a.epochs,a.samples)
