"""
o3c/demand.py
=============
Hot-water demand per local day as 24-point draw curves (kg per hour) fed to the kernel.

O2 uses one deterministic 175 L/day curve (data/demand/demand_profile_uttarakhand.csv, the 100 L/day shape x 1.75). Dynamic
demand is added by O3 for training and stress: each day draws a volume factor and a whole-hour timing shift, and the day's
curve is built with O2's own DemandModel(volume_multiplier, timing_shift_hours). The ranges are ASSUMPTIONS (no measured Indian
draw-off data; plan 8.6; configs demand.stochastic).
"""

from __future__ import annotations

import numpy as np

from o3c import bridge as br  # noqa: F401  (O2 path)
from src.io_utils import load_demand_profile               # noqa: E402
from src.simulation.demand_profile import DemandModel      # noqa: E402


def curve24(volume_factor: float = 1.0, shift_h: float = 0.0) -> np.ndarray:
    dm = DemandModel(load_demand_profile(br.STATE), volume_factor, shift_h)
    return np.array([dm.draw_mass_kg_for_hour(h) for h in range(24)], dtype=float)


class EpisodeDemand:
    def __init__(self, n_days: int, base24: np.ndarray, mode: str = "deterministic", rng: np.random.Generator | None = None,
                 params: dict | None = None):
        base24 = np.asarray(base24, dtype=float)
        if mode == "deterministic":
            self.days = np.tile(base24, (n_days, 1))
            self.factors, self.shifts = np.ones(n_days), np.zeros(n_days)
            return
        if mode != "stochastic":
            raise ValueError(mode)
        p = params or {}
        rng = rng or np.random.default_rng(0)
        lo, hi = p.get("volume_factor_clip", [0.6, 1.4])
        self.factors = np.clip(rng.normal(1.0, p.get("volume_factor_sd", 0.15), n_days), lo, hi)
        self.shifts = rng.choice(np.asarray(p.get("timing_shift_h", [-1, 0, 1]), dtype=float), n_days)
        cache = {0.0: base24}
        rows = []
        for f, s in zip(self.factors, self.shifts):
            if s not in cache:
                cache[s] = curve24(1.0, s)
            rows.append(cache[s] * f)
        self.days = np.array(rows)
