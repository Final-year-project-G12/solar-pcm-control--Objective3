"""
o3c/policies.py
===============
A trained Stable-Baselines3 / sb3-contrib policy as an Episode controller: the observation is built by the SAME ObsBuilder as
in training (o3c/env.py), without domain randomisation or sensor noise unless a stress case asks for it; actions are
deterministic. RecurrentPPO carries its LSTM state through the episode.
"""

from __future__ import annotations

import os

# numpy/MKL (conda) and torch each ship libiomp5md.dll; with one torch thread the duplicate runtime is the documented
# low-risk case. Determinism is checked in tests/test_c_drl.py (same seed -> identical training run).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from o3c.env import ObsBuilder, load_norm
from o3c.safety import validate_action

ALGOS = ("ppo", "dqn", "sac", "rppo")


def load_model(algo: str, path: str):
    import torch
    torch.set_num_threads(1)
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(path, device="cpu")
    import stable_baselines3 as sb3
    return {"ppo": sb3.PPO, "dqn": sb3.DQN, "sac": sb3.SAC}[algo].load(path, device="cpu")


class SB3Controller:
    def __init__(self, algo: str, path: str, regime: int, regime_context: bool = False, name: str | None = None,
                 obs_seed: int = 12345, t_noise_C: float = 0.0, model=None, obs_transform=None,
                 forecast: str = "anen"):
        if algo not in ALGOS:
            raise ValueError(algo)
        self.algo, self.path, self.regime, self.ctx = algo, path, int(regime), bool(regime_context)
        self.name = name or algo.upper()
        self.model = model if model is not None else load_model(algo, path)
        nm = load_norm(self.regime, forecast)
        self.mu, self.sd = np.asarray(nm["mean"], np.float32), np.asarray(nm["std"], np.float32)
        self.obs_seed, self.t_noise = obs_seed, t_noise_C
        self.obs_transform = obs_transform           # stress: e.g. replace PCM fields with the estimator

    def reset(self, ep):
        self.ob = ObsBuilder(ep, np.random.default_rng(self.obs_seed), self.t_noise)
        self._seen = 0
        self.last_z = None
        self.state = None
        self.start = np.ones((1,), dtype=bool)

    def act(self, ep):
        for r in ep.rows[self._seen:]:
            self.ob.update_hygiene(r)
        self._seen = len(ep.rows)
        raw = self.ob.vector()
        if self.obs_transform is not None:
            raw = self.obs_transform(ep, raw)
        x = (raw - self.mu) / self.sd
        self.last_z = x
        if self.ctx:
            x = np.concatenate([x, np.eye(4, dtype=np.float32)[self.regime]])
        if self.algo == "rppo":
            a, self.state = self.model.predict(x[None, :], state=self.state, episode_start=self.start, deterministic=True)
            self.start = np.zeros((1,), dtype=bool)
            a = a[0]
        else:
            a, _ = self.model.predict(x, deterministic=True)
        if self.algo == "sac":
            return int(float(np.asarray(a).reshape(-1)[0]) > 0.0)
        return validate_action(np.asarray(a).reshape(()).astype(np.int64))
