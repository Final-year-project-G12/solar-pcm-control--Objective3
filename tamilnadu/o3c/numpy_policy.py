"""The three selected SAC actors as plain numpy, so the portal needs neither torch nor the training library."""
from pathlib import Path

import numpy as np

from o3c.env import PolicyController

DEPLOY = Path(__file__).resolve().parents[1] / "results_o3c" / "deploy"


class NumpyActor:
    """Deterministic SAC action: tanh(mu(relu(W1 relu(W0 o + b0) + b1)))."""

    def __init__(self, path):
        d = np.load(path)
        self.layers = [(d[f"w{i}"], d[f"b{i}"]) for i in range(len(d.files) // 2)]

    def predict(self, obs, deterministic=True):
        x = np.asarray(obs, np.float32)
        for w, b in self.layers[:-1]:
            x = np.maximum(w @ x + b, 0.0)
        w, b = self.layers[-1]
        return np.tanh(w @ x + b), None


def sac_controller(regime: int) -> PolicyController:
    return PolicyController(NumpyActor(DEPLOY / f"sac_r{regime}.npz"), True)
