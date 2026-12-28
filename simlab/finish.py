"""Run the CPU manipulation, adaptation, gait and monitoring lessons from scratch."""

import argparse
import json
from pathlib import Path

import adapt
import camera_report
import camera_shift
import gait
import imitate
import language
import monitor
import perception
import walk_replay
from lab import atomic_json


def run(root):
    root.mkdir(exist_ok=False, parents=True)
    store = root / "robotics"
    store.mkdir()
    state = {"status": "running", "completed": []}

    def save():
        atomic_json(root / "pipeline.json", state)

    def clone():
        folder = root / "imitation"
        report = imitate.train(folder)
        imitate.track(
            folder,
            report,
            "lesson-4",
            f"sqlite:///{(store / 'tracking.db').as_posix()}",
            (store / "artifacts").as_uri(),
        )

    def camera():
        perception.run(root / "imitation" / "policy.json", store, "lesson-5")
        folder = store / "camera" / "lesson-5"
        camera_report.render(folder)
        shift = camera_shift.check(folder)
        atomic_json(root / "shift.json", shift)
        if shift["updated"]["accurate"] < 10:
            raise ValueError("Recalibration failed")

    for name, task in [
        ("clone", clone),
        ("camera", camera),
        ("feedback", lambda: language.run(store, "feedback-2")),
        ("adapt", lambda: adapt.train(store)),
        ("walk", lambda: gait.train(root / "gait-final.json")),
        ("replay", lambda: walk_replay.render(root)),
        ("audit", lambda: monitor.run(store, "release-1")),
    ]:
        state["active"] = name
        save()
        try:
            task()
        except Exception as exc:
            state.update(status="failed", error=str(exc))
            save()
            raise
        state["completed"].append(name)
    state.update(status="complete", active=None)
    save()
    print(json.dumps(state))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())
