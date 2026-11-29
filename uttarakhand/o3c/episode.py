"""
o3c/episode.py
==============
One simulated year of the installed plant under a controller: the single code path shared by the baselines, the near-oracle,
the MPC, the evaluation scripts and the Gymnasium environment (o3c/env.py), so every number is produced the same way.

* The plant is the unchanged O2 kernel stepped hour by hour (o3c/stepper.py) at the requested time step.
* What a controller may use at decision hour t is `view()`: the tank sensors at the end of hour t-1, the MEASURED weather of
  hour t-1 (never the mean of the hour being decided: the legacy O3 used that, a mild look-ahead), the clock, the draw and
  mains sensors, and a GHI forecast for hours t..t+H-1 issued with information up to t-1 (o3c/forecast.py). PCM temperature,
  melt fraction and stored / recoverable energy are simulator values here (contract: measurable=false); the robustness step
  replaces them with the estimator in o3c/estimator.py.
* Demand: a 24-h curve per local day (O2's 175 L/day curve, optionally scaled or stochastic; o3c/demand.py).
* `secondary=True` runs a twin with the 50 C accounting target in lockstep (temperatures are identical; plan R2).
"""

from __future__ import annotations

import numpy as np

from o3c import bridge as br
from o3c import metrics
from o3c.forecast import make_forecaster
from o3c.safety import validate_action
from o3c.stepper import ENABLE, HourlyStepper


def initial_record(case: br.KernelCase) -> dict:
    """Observation fields at the reset state, with the kernel's definitions (mass-weighted PCM temperature and melt fraction;
    stored / recoverable energy above mains / target)."""
    P, T0, h0, m_w = case.P, case.T0, case.h0, case.m_w
    hp = (P[8], P[9], P[10], P[11], P[12], P[13])
    cp = P[0]
    tm = float((T0 * m_w).sum() / m_w.sum())
    e_st = float((m_w * cp * (T0 - case.mains_C)).sum())
    e_rec = float((m_w * cp * np.maximum(T0 - case.target_C, 0.0)).sum())
    tp, f = tm, 0.0
    has = case.n_caps > 0
    if has.any():
        m_node = case.n_caps * P[23]
        h_m, h_t = br._tmm._h_of_T(case.mains_C, *hp), br._tmm._h_of_T(case.target_C, *hp)
        tf = np.array([br._tmm._T_f_of_h(h0[i], *hp) for i in np.where(has)[0]])
        wts = m_node[has] / m_node[has].sum()
        tp, f = float(wts @ tf[:, 0]), float(wts @ tf[:, 1])
        e_st += float((m_node[has] * (h0[has] - h_m)).sum())
        e_rec += float((m_node[has] * np.maximum(h0[has] - h_t, 0.0)).sum())
    return {"T_top": float(T0[-1]), "T_bottom": float(T0[0]), "T_mean": tm, "T_pcm": tp, "f_melt": f, "draw_kg": 0.0,
            "E_stored_kWh": e_st / 3.6e6, "E_rec_kWh": e_rec / 3.6e6, "T_top_max": float(T0[-1]),
            "T_pcm_max": tp, "T_top_min": float(T0[-1])}


def day_index(weather) -> np.ndarray:
    return np.unique(weather["local_date"].astype(str).to_numpy(), return_inverse=True)[1]


class Episode:
    def __init__(self, regime: int, weather, dt_s: float, *, initial_pcm_state: str | None = None,
                 initial_water_C: float | None = None, stack_anchor: str = "center", n_nodes: int = 10,
                 mains_override_C: float | None = None, fr_tau_alpha_factor: float = 1.0, water_only: bool = False,
                 demand_days: np.ndarray | None = None, demand_scale: float = 1.0, forecast: str = "smart",
                 forecaster=None, secondary: bool = False, ghi_sensor=None, tamb_sensor=None,
                 pcm_estimator_ua: float | None = None):
        self.cfg = br.load_config()
        self.regime, self.weather, self.dt_s = int(regime), weather, float(dt_s)
        self.kw = dict(initial_water_C=initial_water_C, fr_tau_alpha_factor=fr_tau_alpha_factor,
                       mains_override_C=mains_override_C, initial_pcm_state=initial_pcm_state, stack_anchor=stack_anchor,
                       water_only=water_only, n_nodes=n_nodes)
        self.case = br.build_kernel_case(regime, weather.iloc[:1], dt_s, **self.kw)
        self.plant = HourlyStepper(self.case, weather)
        self.twin = HourlyStepper(self.case.with_target(self.cfg["service"]["secondary_C"]), weather,
                                  (self.plant.tamb, self.plant.ghi, self.plant.hod, self.plant.a, self.plant.b,
                                   self.plant.circ)) if secondary else None
        self.n_hours = len(weather)
        self.day = day_index(weather)
        n_days = int(self.day.max()) + 1
        self.demand_days = (np.tile(self.case.demand24, (n_days, 1)) * float(demand_scale) if demand_days is None
                            else np.asarray(demand_days, dtype=float))
        self.ghi_cs = weather["GHI_clearsky_Wm2"].to_numpy(dtype=float)
        # what the sensors report (equal to the truth unless a stress case injects noise / faults)
        self.ghi_meas = self.plant.ghi if ghi_sensor is None else np.asarray(ghi_sensor, dtype=float)
        self.tamb_meas = self.plant.tamb if tamb_sensor is None else np.asarray(tamb_sensor, dtype=float)
        self.forecaster = forecaster or make_forecaster(forecast, self)
        self.estimator = None
        if pcm_estimator_ua is not None and self.case.has_pcm:
            from o3c.estimator import PCMEstimator
            self.estimator = PCMEstimator(self.case, pcm_estimator_ua)
        obs = self.cfg["observation"]
        self._draw_thr, self._draw_cap = float(obs["draw_threshold_kg"]), float(obs["minutes_since_draw_cap"])
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.plant.reset()
        if self.twin is not None:
            self.twin.reset()
        self.last = initial_record(self.case)
        self.prev_action = ENABLE
        self.min_since_draw = self._draw_cap
        self.rows: list[dict] = []
        self.rows50: list[dict] = []
        if getattr(self, "estimator", None) is not None:
            self.estimator.h = None
            self.estimator.start(self.last["T_mean"])

    @property
    def t(self) -> int:
        return self.plant.t

    @property
    def done(self) -> bool:
        return self.plant.done

    def demand_for_hour(self, t: int) -> np.ndarray:
        return self.demand_days[min(int(self.day[min(t, self.n_hours - 1)]), len(self.demand_days) - 1)]

    def view(self) -> dict:
        t = min(self.t, self.n_hours - 1)
        p = max(t - 1, 0)
        L = dict(self.last)
        if self.estimator is not None:                  # PCM fields from the observer, not the simulator
            L.update(self.estimator.fields(L["T_mean"]))
        return {"t": t, "hour_of_day": int(self.plant.hod[t]), "T_top": L["T_top"], "T_bottom": L["T_bottom"],
                "T_mean": L["T_mean"], "T_pcm": L["T_pcm"], "f_melt": L["f_melt"], "E_stored_kWh": L["E_stored_kWh"],
                "E_rec_kWh": L["E_rec_kWh"], "draw_prev_kg": L["draw_kg"], "T_mains_C": self.case.mains_C,
                "min_since_draw": self.min_since_draw, "prev_action": self.prev_action,
                "GHI_prev": float(self.ghi_meas[p]) if self.t > 0 else 0.0,
                "T_amb_prev": float(self.tamb_meas[p]), "GHI_cs_now": float(self.ghi_cs[t]),
                "has_pcm": self.case.has_pcm, "draw_next_sched_kg": float(self.demand_for_hour(t)[int(self.plant.hod[t])])}

    # ------------------------------------------------------------------ dynamics
    def step(self, action) -> dict:
        a = validate_action(action)
        t = self.t
        d24 = self.demand_for_hour(t)
        rec = self.plant.step(a, d24)
        if self.twin is not None:
            self.rows50.append(self.twin.step(a, d24))
        self.rows.append(rec)
        self.min_since_draw = 0.0 if rec["draw_kg"] >= self._draw_thr else min(self.min_since_draw + 60.0, self._draw_cap)
        self.last = rec
        self.prev_action = a
        if self.estimator is not None:
            self.estimator.update(rec["T_mean"])
        return rec

    def summary(self) -> dict:
        s = metrics.summarize(self.rows)
        if not self.case.has_pcm:
            s["hours_pcm_ge_60C"] = 0
            s["shield_pcm_h"] = 0.0
        if self.twin is not None and self.rows50:
            s["E_del_annual_50C_kWh"] = float(sum(r["Edel_Wh"] for r in self.rows50) / 1000.0)
            s["E_del_window_50C_kWh"] = metrics.summarize(self.rows50)["E_del_window_kWh"]
        s["residual_pct"] = self.plant.residual_pct()
        return s


def run(controller, ep: Episode) -> Episode:
    """Run a controller (object with act(ep) -> 0/1 and optional reset(ep)) to the end of the episode."""
    if hasattr(controller, "reset"):
        controller.reset(ep)
    while not ep.done:
        ep.step(controller.act(ep))
    return ep


def replay(actions, ep: Episode) -> Episode:
    for a in actions:
        ep.step(int(a))
    return ep
