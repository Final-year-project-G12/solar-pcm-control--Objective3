"""
o3c/env.py
==========
Gymnasium environment for the DRL controller (L13 / L14) on the 175 L/day plant. One episode = one simulated year of one
regime through o3c/episode.Episode (the same code path as every baseline), trained at 150 s.

Action      Discrete(2): 0 BYPASS, 1 ENABLE (SAC: ContinuousActionWrapper, a 1-D action in [-1, 1] binned at 0)
Observation 29 fields, standardised with train-year B0 statistics (l13/normalisation_r<k>.json):
            the 13 contract readings (hour as sin / cos) + previous action + water / PCM guard margins + GHI forecast for
            hours t..t+5 (o3c/forecast.py, mode set per run) + D+1 mean clear-sky index + forecast spread + forecast validity
            + scheduled next-hour draw with injected error (plan 10.3 demand forecast; never the true future draw) + days since
            the last hygiene day (>= 60 C for 1 h) + sensor-OK flag. PCM temperature, melt fraction and stored / recoverable
            energy are simulator values (contract: estimator needed; L16 stress replaces them with o3c/estimator.py).
Reward      plan 8.5 form, weights pre-registered in l13/preregistration.json before any training:
              r = w_d E_del/E_n - w_u E_unmet/E_n + w_r E_del,window/E_n - w_c switch - w_b unneeded_bypass - lam shield_h
            E_n = B0's mean hourly 45 C delivery on the training years; lam = the break-even exchange rate (cutting ALL of B0's
            shield hours is worth exactly 5 % of annual delivery, the R12 margin). Safety stays in the kernel (shield) and in
            this cost term: no huge scalar penalty (D3).
Domain randomisation (R16, training only, configs domain_randomisation): demand scale, mains offset, collector F_R(tau alpha)
            factor, stochastic daily demand, GHI and temperature sensor noise; evaluation episodes are nominal unless a stress
            case says otherwise.
"""

from __future__ import annotations

import json

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from o3c import bridge as br
from o3c import roles
from o3c.demand import EpisodeDemand
from o3c.episode import Episode
from o3c.stepper import BYPASS, ENABLE

OBS = ["T_top", "T_bottom", "T_mean", "T_pcm", "f_melt", "GHI_prev", "T_amb_prev", "hour_sin", "hour_cos", "draw_prev_kg",
       "T_mains_C", "E_stored_kWh", "E_rec_kWh", "min_since_draw", "prev_action", "margin_water_C", "margin_pcm_C",
       "fc_h0", "fc_h1", "fc_h2", "fc_h3", "fc_h4", "fc_h5", "fc_d1_kc", "fc_spread", "fc_valid", "draw_next_fc_kg",
       "days_since_hygiene", "sensor_ok"]
L13 = roles.RESULTS / "l13"
RESETS = ("solid", "mid", "liquid")


def load_prereg() -> dict:
    return json.loads((L13 / "preregistration.json").read_text())


def load_addendum(name: str) -> dict:
    """An exploratory addendum to the pre-registration (l13/addendum_<name>.json), hash-checked; the original stays frozen."""
    import hashlib
    f = L13 / f"addendum_{name}.json"
    want = (L13 / f"addendum_{name}.sha256").read_text().split()[0]
    if hashlib.sha256(f.read_bytes()).hexdigest() != want:
        raise RuntimeError(f"{f} changed after it was registered")
    return json.loads(f.read_text())


def addendum_weights(name: str | None, regime) -> dict:
    if not name:
        return {}
    return dict(load_addendum(name)["per_regime"].get(str(regime), {}).get("weights_override", {}))


def load_norm(regime: int, forecast: str = "anen") -> dict:
    """Observation scaler: B0 on the training years in the SAME forecast mode (the registered file is the AnEn one; the
    forecast-value runs need their own, because fc_valid is ~constant under AnEn and its tiny std blows up other modes)."""
    f = L13 / (f"normalisation_r{regime}.json" if forecast == "anen" else f"normalisation_r{regime}_{forecast}.json")
    return json.loads(f.read_text())


class ObsBuilder:
    """Observation vector from an Episode view (shared by training, evaluation and the SB3 controller)."""

    def __init__(self, ep: Episode, rng: np.random.Generator, t_noise_C: float = 0.0, demand_fc: dict | None = None):
        self.ep, self.rng, self.t_noise = ep, rng, float(t_noise_C)
        sc = br.load_config()["safety"]
        self.gw, self.gp = float(sc["guard_water_C"]), float(sc["guard_pcm_C"])
        self.hyg_thr = float(br.load_config()["hygiene"]["threshold_C"])
        self.days_since_hyg = 0.0
        self._cur_day, self._hyg_today = -1, False
        n_days = len(ep.demand_days)
        p = demand_fc or br.load_config()["demand"]["forecast_error"]
        self.fc_factor = np.clip(rng.normal(1.0, float(p["volume_sd"]), n_days), 0.3, 2.0)
        self.fc_shift = rng.choice(np.asarray(p["timing_shift_h"], dtype=int), n_days)

    def update_hygiene(self, rec):
        d = int(self.ep.day[rec["hour_index"]])
        if d != self._cur_day:
            if self._cur_day >= 0:
                self.days_since_hyg = 0.0 if self._hyg_today else self.days_since_hyg + 1.0
            self._cur_day, self._hyg_today = d, False
        if rec["T_top_min"] >= self.hyg_thr:
            self._hyg_today = True

    def vector(self) -> np.ndarray:
        ep = self.ep
        v = ep.view()
        t = v["t"]
        n = lambda x: x + (self.rng.normal(0.0, self.t_noise) if self.t_noise else 0.0)       # noqa: E731
        ang = 2.0 * np.pi * v["hour_of_day"] / 24.0
        fc = ep.forecaster.ghi(t, 6)
        mode = getattr(ep.forecaster, "mode", "smart")
        d1 = (float(ep.forecaster.fc["d1_kc"][t - 1]) if mode == "anen" and t > 0
              and np.isfinite(ep.forecaster.fc["d1_kc"][t - 1]) else float(ep.forecaster.kc[t]) if hasattr(ep.forecaster, "kc")
              else 1.0)
        spread = ep.forecaster.spread(t) if hasattr(ep.forecaster, "spread") else 0.0
        valid = (float(np.mean(ep.forecaster.released)) if mode == "anen" else 1.0 if mode in ("smart", "perfect") else 0.0)
        day = int(ep.day[t])
        hs = (v["hour_of_day"] - int(self.fc_shift[min(day, len(self.fc_shift) - 1)])) % 24
        draw_fc = float(ep.case.demand24[hs] * self.fc_factor[min(day, len(self.fc_factor) - 1)])   # schedule + error
        T_top, T_pcm = n(v["T_top"]), n(v["T_pcm"])
        return np.array([T_top, n(v["T_bottom"]), n(v["T_mean"]), T_pcm, v["f_melt"], v["GHI_prev"], n(v["T_amb_prev"]),
                         np.sin(ang), np.cos(ang), v["draw_prev_kg"], v["T_mains_C"], v["E_stored_kWh"], v["E_rec_kWh"],
                         v["min_since_draw"], float(v["prev_action"]), self.gw - T_top,
                         (self.gp - T_pcm) if v["has_pcm"] else (self.gw - T_top), *fc, d1, spread, valid, draw_fc,
                         self.days_since_hyg, 1.0], dtype=np.float32)


def reward_terms(rec: dict, prev_action: int, has_pcm: bool, w: dict, window: set) -> dict:
    en = w["E_norm_Wh"]
    switch = float(int(rec["action"]) != int(prev_action))
    unneeded = float(rec["action"] == BYPASS and rec["loop_available"] and rec["T_top_max"] < w["unneeded_top_below_C"]
                     and (not has_pcm or rec["T_pcm_max"] < w["unneeded_pcm_below_C"]))
    shield_h = (rec["shield_water_s"] + rec["shield_pcm_s"]) / 3600.0
    t = {"r_del": w["w_d"] * rec["Edel_Wh"] / en, "r_unmet": -w["w_u"] * rec["Q_unmet_Wh"] / en,
         "r_window": w["w_r"] * rec["Edel_Wh"] / en if rec["hour_of_day"] in window else 0.0,
         "r_switch": -w["w_c"] * switch, "r_bypass": -w["w_b"] * unneeded, "r_shield": -w["lam"] * shield_h}
    t["reward"] = sum(t.values())
    return t


class UKEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, regime: int, purpose: str = "train", years=None, dt_s: float | None = None, forecast: str = "anen",
                 domain_randomize: bool = True, stochastic_demand: bool = True, resets=RESETS, random_initial_water=True,
                 regime_context: bool = False, eval_kwargs: dict | None = None, weights_override: dict | None = None):
        super().__init__()
        br.verify_contract()
        self.cfg = br.load_config()
        self.regime, self.purpose = int(regime), purpose
        self.years = list(years) if years is not None else roles.years_for(purpose)
        self.dt = float(dt_s or self.cfg["time_step_s"]["train"])
        self.forecast, self.dr, self.stoch = forecast, bool(domain_randomize), bool(stochastic_demand)
        self.resets, self.rand_water = tuple(resets), bool(random_initial_water)
        self.ctx = bool(regime_context)
        self.eval_kwargs = dict(eval_kwargs or {})
        pr = load_prereg()
        self.w = {**pr["weights"], **pr["per_regime"][str(self.regime)], **(weights_override or {})}
        nm = load_norm(self.regime, self.forecast)
        self.mu, self.sd = np.asarray(nm["mean"], np.float32), np.asarray(nm["std"], np.float32)
        n = len(OBS) + (4 if self.ctx else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self.window = set(self.cfg["service"]["window_hours"])
        self._wcache = {}
        self.ep = None

    def _weather(self, y):
        if y not in self._wcache:
            self._wcache[y] = roles.load_weather(self.regime, y, roles.role_of(y))
        return self._wcache[y]

    def _obs(self):
        x = (self.ob.vector() - self.mu) / self.sd
        if self.ctx:
            x = np.concatenate([x, np.eye(4, dtype=np.float32)[self.regime]])
        return x.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        o = options or {}
        rng = self.np_random
        year = int(o.get("year", self.years[int(rng.integers(len(self.years)))]))
        reset = o.get("reset", self.resets[int(rng.integers(len(self.resets)))])
        w = self._weather(year)
        kw = {"initial_pcm_state": reset, "forecast": self.forecast, **self.eval_kwargs}
        tn = 0.0
        if self.dr and not o.get("nominal", False):
            d = self.cfg["domain_randomisation"]
            base_mains = br.mains_C(self.regime)
            kw["mains_override_C"] = base_mains + float(rng.uniform(*d["mains_offset_C"]))
            kw["fr_tau_alpha_factor"] = float(rng.uniform(*d["collector_fr_tau_alpha_factor"]))
            scale = float(rng.uniform(*d["demand_scale"]))
            g = w["GHI_Wm2"].to_numpy(float)
            kw["ghi_sensor"] = np.maximum(g * (1.0 + rng.normal(0.0, d["ghi_sensor_noise_frac"], len(g))), 0.0)
            tn = float(d["t_sensor_noise_C"])
        else:
            scale = float(o.get("demand_scale", 1.0))
        if self.rand_water and not o.get("nominal", False):
            kw["initial_water_C"] = float(rng.uniform(*self.cfg["reset"]["train_random_initial_water_C"]))
        ep = Episode(self.regime, w, self.dt, **kw)
        n_days = len(ep.demand_days)
        if self.stoch and not o.get("nominal", False):
            dem = EpisodeDemand(n_days, ep.case.demand24, "stochastic", np.random.default_rng(int(rng.integers(2**31))),
                                self.cfg["demand"]["stochastic"])
            ep.demand_days = dem.days * scale
        else:
            ep.demand_days = ep.demand_days * scale
        self.ep = ep
        # nominal episodes use the evaluation seed of o3c/policies.SB3Controller, so both paths see the same draw forecast
        self.ob = ObsBuilder(ep, np.random.default_rng(12345 if o.get("nominal", False) else int(rng.integers(2**31))), tn)
        self.year, self.reset_state = year, reset
        return self._obs(), {"year": year, "reset": reset}

    def step(self, action):
        a = int(np.asarray(action).reshape(-1)[0]) if not isinstance(action, (int, np.integer)) else int(action)
        prev = self.ep.prev_action
        rec = self.ep.step(a)
        self.ob.update_hygiene(rec)
        terms = reward_terms(rec, prev, self.ep.case.has_pcm, self.w, self.window)
        done = self.ep.done
        info = {**terms, "shield_h": (rec["shield_water_s"] + rec["shield_pcm_s"]) / 3600.0}
        if done:
            info["episode_summary"] = self.ep.summary()
        return (self._obs() if not done else np.zeros(self.observation_space.shape, np.float32)), float(terms["reward"]), \
            done, False, info


class ContinuousActionWrapper(gym.ActionWrapper):
    """1-D continuous action for SAC, binned to the two physical actions (a > 0 -> ENABLE)."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def action(self, a):
        return int(float(np.asarray(a).reshape(-1)[0]) > 0.0)
