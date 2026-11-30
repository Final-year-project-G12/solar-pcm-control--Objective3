"""
o3c/forecast.py
===============
GHI forecasts a controller may use at decision hour t (plan 10.3). Every forecaster returns GHI for hours t..t+H-1 using
information up to the end of hour t-1 only, except the clear-sky GHI, which is solar geometry and known in advance.

  perfect  the episode's own future GHI (upper bound only; never a deployable result)
  smart    smart persistence on the clear-sky index (Inman et al. 2013): Kc = GHI(t-1) / GHI_cs(t-1), clipped to [0, 1.2] and
           held at its last daytime value through the night (1.0 before the first daytime hour); GHI_hat(t+h) = Kc x GHI_cs(t+h)
  none     zeros (the no-forecast ablation)
  anen     the analog ensemble (o3c/anen.py, L12), issued on the same information set
"""

from __future__ import annotations

import numpy as np

KC_CLIP = (0.0, 1.2)
CS_DAY_WM2 = 20.0
MODES = ("perfect", "smart", "none", "anen")


def smart_kc(ghi_meas: np.ndarray, ghi_cs: np.ndarray) -> np.ndarray:
    """kc[t] = the clear-sky index known at decision hour t (from hour t-1), held through night hours."""
    n = len(ghi_meas)
    kc = np.ones(n, dtype=float)
    last = 1.0
    for t in range(1, n):
        if ghi_cs[t - 1] > CS_DAY_WM2:
            last = min(max(ghi_meas[t - 1] / ghi_cs[t - 1], KC_CLIP[0]), KC_CLIP[1])
        kc[t] = last
    return kc


class Forecaster:
    mode = "base"

    def ghi(self, t: int, H: int) -> np.ndarray:
        raise NotImplementedError


class Perfect(Forecaster):
    mode = "perfect"

    def __init__(self, ep):
        self.g = ep.plant.ghi

    def ghi(self, t, H):
        out = np.zeros(H)
        seg = self.g[t:t + H]
        out[:len(seg)] = seg
        return out


class Smart(Forecaster):
    mode = "smart"

    def __init__(self, ep):
        self.cs = ep.ghi_cs
        self.kc = smart_kc(ep.ghi_meas, ep.ghi_cs)

    def ghi(self, t, H):
        out = np.zeros(H)
        seg = self.cs[t:t + H]
        out[:len(seg)] = self.kc[t] * seg
        return out


class NoForecast(Forecaster):
    mode = "none"

    def __init__(self, ep):
        pass

    def ghi(self, t, H):
        return np.zeros(H)


def make_forecaster(mode: str, ep) -> Forecaster:
    if mode not in MODES:
        raise ValueError(f"forecast mode must be one of {MODES}")
    if mode == "anen":
        from o3c.anen import AnEnForecaster
        return AnEnForecaster.for_episode(ep)
    return {"perfect": Perfect, "smart": Smart, "none": NoForecast}[mode](ep)
