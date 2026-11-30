"""
o3c/stepper.py
==============
Hour-by-hour stepping of the UNCHANGED O2 multinode kernel (same method as the legacy o3/stepper.py, which passed the
1e-9 equivalence on the 50 L plant; re-proven on the 100 L / 175 L/day plant, PCM and water-only, in
tests/test_c_equivalence.py).

Each step calls the compiled `_kernel` on a one-hour slice and carries the end-of-hour node temperatures and enthalpies
(the PCM enthalpies of the capsule nodes in regimes 0-2).
    0 = BYPASS  collector loop off for the hour (circ = a = b = 0)
    1 = ENABLE  real collector coefficients; the kernel's own cutoff and the shield (water 72 C, PCM 62 C) still decide
                whether the loop runs. The policy cannot override the shield.
`clone()` copies the carried state, so the near-oracle and the MPC can roll the real kernel forward and come back.
"""

from __future__ import annotations

import numpy as np

from o3c import bridge as br

BYPASS, ENABLE = 0, 1

# column index of the kernel's hourly record (tank_model_multinode._kernel, `hr`)
HR = {"T_top": 0, "T_mean": 1, "T_pcm": 2, "f_melt": 3, "Q_coll_Wh": 4, "Q_load_Wh": 5, "Q_pcm_Wh": 6,
      "Q_loss_Wh": 7, "Q_unmet_Wh": 8, "draw_kg": 9, "vol_ge_target_kg": 10, "Edel_Wh": 11, "T_top_min": 12,
      "T_top_max": 13, "T_pcm_max": 14, "f_min": 15, "f_max": 16, "E_stored_kWh": 17, "E_rec_kWh": 18,
      "T_bottom": 19, "Q_load_net_Wh": 20}


class HourlyStepper:
    """One episode's weather arrays and the carried kernel state."""

    def __init__(self, case: br.KernelCase, weather, _arrays=None):
        self.case = case
        self.weather = weather
        self.n_hours = len(weather)
        if _arrays is None:
            _arrays = (weather["T_amb_C"].to_numpy(dtype=float), weather["GHI_Wm2"].to_numpy(dtype=float),
                       br.hour_of_day_array(weather), *br.collector_arrays(weather, case.system_config))
        self.tamb, self.ghi, self.hod, self.a, self.b, self.circ = _arrays
        self._k = br.kernel()
        self._zero1 = np.zeros(1)
        self.reset()

    def reset(self, T0=None, h0=None):
        self.t = 0
        self.T = (self.case.T0 if T0 is None else np.asarray(T0, dtype=float)).copy()
        self.h = (self.case.h0 if h0 is None else np.asarray(h0, dtype=float)).copy()
        self.residual_J = 0.0
        self.collector_J = 0.0

    def clone(self, case: br.KernelCase | None = None) -> "HourlyStepper":
        """Same weather, same position and kernel state; optionally another case (e.g. the 50 C accounting)."""
        s = HourlyStepper(case or self.case, self.weather,
                          (self.tamb, self.ghi, self.hod, self.a, self.b, self.circ))
        s.t, s.T, s.h = self.t, self.T.copy(), self.h.copy()
        s.residual_J, s.collector_J = self.residual_J, self.collector_J
        return s

    @property
    def done(self) -> bool:
        return self.t >= self.n_hours

    def step(self, action: int, demand24: np.ndarray | None = None) -> dict:
        """Advance one hour. Returns the kernel's hourly record plus shield / limit seconds."""
        if self.done:
            raise RuntimeError("episode finished")
        t = self.t
        on = 1.0 if int(action) == ENABLE else 0.0
        sl = slice(t, t + 1)
        d24 = self.case.demand24 if demand24 is None else demand24
        hr, node_T, node_h, sc = self._k(self._zero1, self.tamb[sl], self.hod[sl], self.a[sl] * on, self.b[sl] * on,
                                         self.circ[sl] * on, d24, self.case.m_w, self.case.n_caps, self.case.loss_ua,
                                         self.case.P, self.T, self.h, 1.0)
        self.T = node_T[0].copy()
        self.h = node_h[0].copy()
        self.residual_J += (sc[0] + sc[7]) - (sc[2] + sc[3] + sc[8])
        self.collector_J += sc[0]
        self.t += 1
        row = hr[0]
        out = {k: float(row[i]) for k, i in HR.items()}
        out.update({
            "hour_index": t, "hour_of_day": int(self.hod[t]), "GHI_Wm2": float(self.ghi[t]),
            "T_amb_C": float(self.tamb[t]), "action": int(action), "loop_available": bool(self.circ[t] > 0.5),
            "shield_water_s": float(sc[26]), "shield_pcm_s": float(sc[27]), "over_limit_s": float(sc[28]),
            "n_shield_water": int(sc[13]), "n_shield_pcm": int(sc[14]), "n_hard_violations": int(sc[11]),
            "max_water_C": float(sc[9]), "max_pcm_C": float(sc[10]) if self.case.has_pcm else float(sc[9]),
            "collector_J": float(sc[0]),
        })
        return out

    def residual_pct(self) -> float:
        return abs(self.residual_J) / max(abs(self.collector_J), 1.0) * 100.0
