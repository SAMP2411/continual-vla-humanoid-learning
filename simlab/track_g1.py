"""Log G1 supply transfers separately from the VLA experiments."""

import json
from pathlib import Path

from mlops import exp_id, get_client, log_once
from ops import sha


def track():
    root = Path(__file__).resolve().parent
    store = root / "runs/robotics"
    store.mkdir(exist_ok=True, parents=True)
    file = root / "runs/medical/report.json"
    runs = json.loads(file.read_text())
    assisted = [r for r in runs if r["assist_nm"] > 0]
    control = [r for r in runs if r["assist_nm"] == 0]
    if len(assisted) != 5 or len(control) != 1:
        raise ValueError("Expected five assisted trials and one control")
    client = get_client(f"sqlite:///{(store / 'tracking.db').as_posix()}")
    exp = exp_id(client, (store / "artifacts").as_uri(), name="simlab-g1-supplies")
    artifacts = [
        file,
        root / "g1_medical.py",
        root / "g1_workbench.py",
        root / "inspire_assets.py",
        root / "g1_assets.py",
    ]
    params = {f.name: sha(f) for f in artifacts}
    params.update(hand="Inspire DFQ", interior_cm="15x15x5", feedback="simulation state")
    metrics = [
        ("assisted_passes", sum(r["success"] for r in assisted), 0),
        ("unassisted_passes", int(control[0]["success"]), 0),
        ("min_wall_mm", min(i["wall_mm"] for r in assisted for i in r["items"].values()), 0),
    ]
    import hashlib

    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    return log_once(client, exp, "supplies-" + key, "g1-transfer", params, metrics, artifacts)


if __name__ == "__main__":
    print(track())
