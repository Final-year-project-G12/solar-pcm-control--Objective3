"""
o3c/controllers.py
==================
Controllers compared in Objective 3 on the 175 L/day plant (plan 8, 0.1). Each has act(ep) -> 0 (BYPASS) / 1 (ENABLE) and
sees only ep.view() and ep.forecaster (information up to the end of the previous hour).

  B0   always enable: the installed plant as Objective 2 released it, protected by the in-kernel shield
  B1   reactive rule: bypass if T_top >= theta_top or (PCM tank) T_pcm >= theta_pcm (grid in configs, tuned on 2020-2021)
  B2   forecast-aware rule: B1, plus a pre-emptive bypass when the PCM (water-only tank: the top node) is above theta_pcm_pre
       (theta_top_pre) and the forecast GHI mean over the next horizon_h hours is >= ghi_ahead (it will reach the guard anyway)
  B3   MPC (plan 0.1 item 2): every daylight hour, roll the real kernel forward horizon_h hours on a 150 s model under the GHI
       forecast and a 24 h persistence ambient forecast, for the all-enable plan and every bypass block (start offset x
       length); choose the plan with the fewest predicted shield seconds whose predicted delivery is >= delivery_floor x the
       all-enable plan's; apply its first action; re-plan next hour
  B4   random (diagnostic floor)
  SB3  a trained Stable-Baselines3 policy (o3c/env.py builds its observation from the same view)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from o3c import bridge as br
from o3c.stepper import BYPASS, ENABLE, HourlyStepper


class B0AlwaysOn:
    name = "B0"

    def act(self, ep):
        return ENABLE


class B1Reactive:
    name = "B1"

    def __init__(self, theta_top_C: float = 72.0, theta_pcm_C: float = 62.0):
        self.theta_top, self.theta_pcm = float(theta_top_C), float(theta_pcm_C)

    @property
    def params(self):
        return {"theta_top_C": self.theta_top, "theta_pcm_C": self.theta_pcm}

    def act(self, ep):
        v = ep.view()
        if v["T_top"] >= self.theta_top or (v["has_pcm"] and v["T_pcm"] >= self.theta_pcm):
            return BYPASS
        return ENABLE


class B2Forecast(B1Reactive):
    name = "B2"

    def __init__(self, theta_top_C=72.0, theta_pcm_C=62.0, theta_pcm_pre_C=59.0, ghi_ahead_Wm2=500.0, horizon_h=4,
                 theta_top_pre_C=66.0):
        super().__init__(theta_top_C, theta_pcm_C)
        self.theta_pre, self.ghi_ahead, self.horizon = float(theta_pcm_pre_C), float(ghi_ahead_Wm2), int(horizon_h)
        self.theta_top_pre = float(theta_top_pre_C)       # water-only tank (regime 3): the pre-emptive test is on T_top

    @property
    def params(self):
        return {**super().params, "theta_pcm_pre_C": self.theta_pre, "ghi_ahead_Wm2": self.ghi_ahead,
                "horizon_h": self.horizon, "theta_top_pre_C": self.theta_top_pre}

    def act(self, ep):
        if super().act(ep) == BYPASS:
            return BYPASS
        v = ep.view()
        hot = v["T_pcm"] >= self.theta_pre if v["has_pcm"] else v["T_top"] >= self.theta_top_pre
        if hot and ep.forecaster.ghi(v["t"], self.horizon).mean() >= self.ghi_ahead:
            return BYPASS
        return ENABLE


class B4Random:
    name = "B4"

    def __init__(self, seed: int = 0, p_enable: float = 0.5):
        self.rng = np.random.default_rng(seed)
        self.p = float(p_enable)

    def act(self, ep):
        return int(self.rng.random() < self.p)


class FixedActions:
    """Replay a precomputed action sequence (near-oracle replay)."""

    def __init__(self, actions, name="fixed"):
        self.actions = np.asarray(actions, dtype=int)
        self.name = name

    def act(self, ep):
        return int(self.actions[ep.t])


# ---------------------------------------------------------------------------- MPC
def model_arrays(case: br.KernelCase, ghi: np.ndarray, tamb: np.ndarray):
    """Collector coefficients for a forecast weather segment, through O2's own _collector_arrays."""
    a, b, circ = br.collector_arrays(pd.DataFrame({"GHI_Wm2": ghi, "T_amb_C": tamb}), case.system_config)
    return a, b, circ


def rollout(model_case, T, h, ghi, tamb, hod, demand_rows, plan):
    """Run one plan on a model stepper from state (T, h); returns (delivery Wh, shield seconds)."""
    H = len(plan)
    a, b, circ = model_arrays(model_case, ghi, tamb)
    st = HourlyStepper(model_case, np.zeros(H), (tamb, ghi, hod, a, b, circ))
    st.reset(T, h)
    e = s = 0.0
    for k in range(H):
        r = st.step(int(plan[k]), demand_rows[k])
        e += r["Edel_Wh"]
        s += r["shield_water_s"] + r["shield_pcm_s"]
    return e, s


class B3MPC:
    name = "B3"

    def __init__(self, cfg: dict | None = None):
        c = cfg or br.load_config()["mpc"]
        self.H = int(c["horizon_h"])
        self.floor = float(c["delivery_floor"])
        self.plans = [np.ones(self.H, dtype=int)]
        for s0 in c["start_offsets_h"]:
            for L in c["block_lengths_h"]:
                p = np.ones(self.H, dtype=int)
                p[int(s0):int(s0) + int(L)] = BYPASS
                self.plans.append(p)
        self.model_dt = float(c["model_dt_s"])
        self.cutoff = None
        self.n_plans_run = 0

    def reset(self, ep):
        self.model_case = br.build_kernel_case(ep.regime, ep.weather.iloc[:1], self.model_dt, **ep.kw)
        self.cutoff = float(self.model_case.system_config["collector"]["min_irradiance_cutoff_Wm2"])

    def act(self, ep):
        t = ep.t
        H = min(self.H, ep.n_hours - t)
        ghi = ep.forecaster.ghi(t, H)
        if ghi[0] <= self.cutoff:
            return ENABLE                       # the loop would not run this hour anyway (kernel cutoff)
        idx = np.arange(t, t + H)
        tamb = np.where(idx - 24 >= 0, ep.tamb_meas[np.maximum(idx - 24, 0)], ep.tamb_meas[max(t - 1, 0)])
        hod = ep.plant.hod[t:t + H]
        dem = [ep.demand_for_hour(k) for k in idx]
        T, h = ep.plant.T, ep.plant.h
        best = None
        e0 = None
        for p in self.plans:
            e, s = rollout(self.model_case, T, h, ghi, tamb, hod, dem, p[:H])
            self.n_plans_run += 1
            if e0 is None:
                e0 = e
            if e < self.floor * e0 - 1e-9:
                continue
            key = (s, -e)
            if best is None or key < best[0]:
                best = (key, p)
        return int(best[1][0])


def make(name: str, params: dict | None = None, seed: int = 0):
    params = params or {}
    if name == "B0":
        return B0AlwaysOn()
    if name == "B1":
        return B1Reactive(**params)
    if name == "B2":
        return B2Forecast(**params)
    if name == "B3":
        return B3MPC()
    if name == "B4":
        return B4Random(seed, br.load_config()["baselines"]["b4_p_enable"])
    raise ValueError(name)
