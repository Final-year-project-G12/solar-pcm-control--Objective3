"""
o3c/estimator.py
================
PCM-state estimator (contract: T_pcm, f_melt, stored and recoverable energy are measurable=false). A real controller only has
the tank thermocouples, so these fields come from an enthalpy observer driven by the MEASURED mean water temperature:

    h_hat(t+1) = h_hat(t) + UA_eff * (T_mean(t) - T_pcm(h_hat(t))) * 3600 / m_pcm        (one update per control hour)
    T_pcm_hat, f_hat = O2's own enthalpy curve of the installed PCM (_T_f_of_h), h_hat starts at h(T_mean at reset)
    E_stored_hat = m_w cp (T_mean - mains) + m_pcm (h_hat - h(mains));   E_rec_hat = m_w cp max(T_mean - 45, 0) + m_pcm max(h_hat - h(45), 0)

UA_eff (W/K, one scalar per regime) is calibrated on ONE training year (2019, B0) by minimising the RMSE of f_hat against the
simulator's melt fraction (scripts/l16_stress.py calibrate). On the water-only tank the fields stay the measured water values.
"""

from __future__ import annotations

import json

import numpy as np

from o3c import bridge as br
from o3c import roles

PATH = roles.RESULTS / "l16" / "estimator.json"


class PCMEstimator:
    def __init__(self, case: br.KernelCase, ua_W_K: float):
        P = case.P
        self.hp = (P[8], P[9], P[10], P[11], P[12], P[13])
        self.m_pcm = float((case.n_caps * P[23]).sum())
        self.m_w = float(case.m_w.sum())
        self.cp = float(P[0])
        self.mains, self.target = case.mains_C, case.target_C
        self.ua = float(ua_W_K)
        self.h_m = br._tmm._h_of_T(self.mains, *self.hp)
        self.h_t = br._tmm._h_of_T(self.target, *self.hp)
        self.h = None

    def start(self, T_mean: float):
        self.h = br._tmm._h_of_T(float(T_mean), *self.hp)

    def update(self, T_mean: float):
        if self.h is None:
            self.start(T_mean)
            return
        Tp, _ = br._tmm._T_f_of_h(self.h, *self.hp)
        self.h += self.ua * (float(T_mean) - Tp) * 3600.0 / self.m_pcm

    def fields(self, T_mean: float) -> dict:
        Tp, f = br._tmm._T_f_of_h(self.h, *self.hp)
        e_st = self.m_w * self.cp * (T_mean - self.mains) + self.m_pcm * (self.h - self.h_m)
        e_rec = self.m_w * self.cp * max(T_mean - self.target, 0.0) + self.m_pcm * max(self.h - self.h_t, 0.0)
        return {"T_pcm": float(Tp), "f_melt": float(f), "E_stored_kWh": e_st / 3.6e6, "E_rec_kWh": e_rec / 3.6e6}


def load_ua(regime: int) -> float:
    return float(json.loads(PATH.read_text())[str(regime)]["ua_W_K"])
