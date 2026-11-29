"""
o3c/deploy.py
=============
The controller AS DEPLOYED (plan 8.4, 10.4) and the stress-case wrappers used in L16.

* Deployed(inner): every hour the sensor reading (o3c/safety.SensorMonitor: GHI vs clear-sky, night GHI, stuck, range,
  missing, stale) is checked first; on a fault the B0 action (ENABLE, the shield still protects) is used and logged. A learned
  policy additionally falls back to B0 when its observation is out of distribution (any standardised field beyond
  |z| > ood_z of the training-year statistics). The kernel shield stays the only actuator override.
* NoisyForecaster: multiplicative error / bias on every forecast value (stress: forecast error 10-50 %, bias).
* Restart(inner, at_hour): the controller loses its memory at `at_hour` (power loss): reset() is called again.
"""

from __future__ import annotations

import numpy as np

from o3c.safety import Reading, SensorMonitor
from o3c.stepper import ENABLE


class Deployed:
    def __init__(self, inner, ood_z: float | None = 6.0, monitor: SensorMonitor | None = None, age_h=None):
        self.inner, self.ood_z = inner, ood_z
        self.monitor = monitor or SensorMonitor()
        self.name = getattr(inner, "name", "ctl")
        self.age_h = age_h                     # optional array: age of the reading per hour (stale-data stress)
        self.n_failsafe = self.n_ood = 0
        self.fallback_hours: list[int] = []

    def reset(self, ep):
        if hasattr(self.inner, "reset"):
            self.inner.reset(ep)
        self.monitor = SensorMonitor()
        self.n_failsafe = self.n_ood = 0
        self.fallback_hours = []

    def act(self, ep):
        v = ep.view()
        t = v["t"]
        p = max(t - 1, 0)
        r = Reading(hour_index=t, GHI_Wm2=v["GHI_prev"], GHI_clearsky_Wm2=float(ep.ghi_cs[p]) if t > 0 else 0.0,
                    T_top_C=v["T_top"], T_bottom_C=v["T_bottom"], T_amb_C=v["T_amb_prev"],
                    age_h=float(self.age_h[t]) if self.age_h is not None else 0.0)
        a = self.inner.act(ep)                 # always called, so recurrent / counting controllers keep their state
        if t > 0 and self.monitor.check(r):
            self.n_failsafe += 1
            self.fallback_hours.append(t)
            return ENABLE
        if self.ood_z is not None and hasattr(self.inner, "last_z") and self.inner.last_z is not None:
            if np.nanmax(np.abs(self.inner.last_z)) > self.ood_z:
                self.n_ood += 1
                self.fallback_hours.append(t)
                return ENABLE
        return a


class NoisyForecaster:
    def __init__(self, base, sd_frac: float = 0.0, bias_frac: float = 0.0, seed: int = 0):
        self.base, self.sd, self.bias = base, float(sd_frac), float(bias_frac)
        self.rng = np.random.default_rng(seed)
        self.mode = getattr(base, "mode", "smart")
        for k in ("fc", "kc", "released", "spread"):
            if hasattr(base, k):
                setattr(self, k, getattr(base, k))

    def ghi(self, t, H):
        g = self.base.ghi(t, H)
        return np.maximum(g * (1.0 + self.bias + self.rng.normal(0.0, self.sd, len(g))), 0.0)


class Restart:
    def __init__(self, inner, at_hour: int = 4380):
        self.inner, self.at = inner, int(at_hour)
        self.name = getattr(inner, "name", "ctl")

    def reset(self, ep):
        if hasattr(self.inner, "reset"):
            self.inner.reset(ep)

    def act(self, ep):
        if ep.t == self.at and hasattr(self.inner, "reset"):
            self.inner.reset(ep)
            if hasattr(self.inner, "_seen"):
                self.inner._seen = len(ep.rows)
        return self.inner.act(ep)
