"""Cache post-approach states and reference motion for branching physics trials."""

from pathlib import Path

import mujoco as mj
import numpy as np
from g1_coil import run

ROOT = Path(__file__).parent / "runs" / "servo"
STATE = mj.mjtState.mjSTATE_INTEGRATION
START = 800
END = 1550


def capture():
    ROOT.mkdir(exist_ok=True, parents=True)
    records = [[], []]
    states = []

    def tap(m, d, a, tick, target):
        if tick == START:
            x = np.zeros(mj.mj_stateSize(m, STATE))
            mj.mj_getState(m, d, x, STATE)
            states.append(x)
        if START <= tick < END:
            records[a].append(target.copy())

    stats = run(12, servo=tap)[2]
    assert stats["success"]
    np.savez(ROOT / "reference.npz", state=states, targets=records)


if __name__ == "__main__":
    capture()
