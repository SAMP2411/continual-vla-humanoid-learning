"""NumPy student for bounded recovery actions. Only two training prompts are supported."""

import json
from hashlib import sha256

import numpy as np

PROMPTS = ("place syringe", "place catheter")


def contrast(image):
    rgb = np.asarray(image, dtype=float)
    return float((rgb[:, :80].mean() - rgb[:, 80:].mean()) / 10)


def features(prompt, delta, light, shift, force):
    task = 2 * PROMPTS.index(prompt) - 1
    x = float(np.clip(delta / 80, -1.5, 1.5))
    u = shift / 9
    f, g = np.tanh(np.maximum(force, 0) / 2)
    return [
        1,
        task,
        light,
        x,
        x * x,
        u,
        u * u,
        u * task,
        u * x,
        u * light,
        u * u * task,
        f,
        g,
        f * g,
        task * f,
        task * g,
        abs(f - g),
    ]


def checksum(weights):
    return sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest()[:16]


class Policy:
    def __init__(self, path):
        data = json.loads(path.read_text())
        self.w = np.asarray(data["weights"], float)
        if (
            self.w.shape != (17,)
            or not np.isfinite(self.w).all()
            or checksum(self.w) != data["sha"]
        ):
            raise ValueError("Invalid student weights")

    def score(self, shift, force):
        return float(np.clip(np.dot(features(*self.context, shift, force), self.w), 0, 1))

    def aim(self, prompt, delta, image):
        self.context = prompt, delta, contrast(image)
        # Penalize extrapolation away from the depth estimate.
        offsets = np.linspace(-0.75, 0.75, 31)
        values = [self.score(u, [0, 0]) - 0.02 * u * u for u in offsets]
        self.shift = float(offsets[np.argmax(values)])
        return self.shift

    def grip(self, prompt, delta, close, force):
        if (prompt, delta) != self.context[:2]:
            raise ValueError("Missing visual observation")
        risk = 1 - self.score(self.shift, force)
        # At high pressure, ease the pinch. At weak pressure, preserve a closed grasp.
        pressure = np.tanh((float(np.max(force)) - 2.5) / 2)
        return float(np.clip(close * (1 - 0.012 * risk * pressure), 0, 1))
