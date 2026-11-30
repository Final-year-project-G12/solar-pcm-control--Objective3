"""
o3c/metrics.py
==============
Episode metrics from the stepper's hourly records, in the units O2 reports (plan R2, R9, R12; D6, D8):

* annual delivered energy at the service target (45 C primary; 50 C via KernelCase.with_target, never pooled) - the R12 gate
* evening-window delivery (O2 WINDOW_HOURS 18:00-09:00 local), unmet demand, collector gain
* shield hours (water and PCM, as O2: shield_water_h + shield_pcm_h), hard-limit hours, hard violations
* hygiene (R9): O2's own src.design.box.hygiene on the hourly minimum of the top node (T_w_min_C), so O3 and O2 hygiene
  numbers are the same function of the same quantity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from o3c import bridge as br  # noqa: F401  (puts the O2 snapshot on sys.path)
from src.design.box import hygiene as _o2_hygiene   # noqa: E402

WH_PER_KWH = 1000.0


def hourly_frame(rows: list[dict]) -> pd.DataFrame:
    """Stepper records as a frame with O2's hourly column names where they exist."""
    df = pd.DataFrame(rows)
    return df.rename(columns={"T_top_min": "T_w_min_C", "T_top_max": "T_w_max_C", "T_top": "T_w_C", "Edel_Wh": "Edel_target_Wh"})


def hygiene(rows: list[dict], threshold_C: float | None = None) -> dict:
    """Share of days with the top layer >= threshold for a whole hour, and the longest gap in days (O2's definition)."""
    thr = float(br.load_config()["hygiene"]["threshold_C"] if threshold_C is None else threshold_C)
    df = hourly_frame(rows)[["T_w_min_C"]].reset_index(drop=True)
    return _o2_hygiene(df, thr)


def summarize(rows: list[dict]) -> dict:
    cfg = br.load_config()
    window = set(cfg["service"]["window_hours"])
    hod = np.array([r["hour_of_day"] for r in rows])
    edel = np.array([r["Edel_Wh"] for r in rows])
    actions = np.array([r["action"] for r in rows])
    out = {
        "E_del_annual_kWh": float(edel.sum() / WH_PER_KWH),
        "E_del_window_kWh": float(edel[np.isin(hod, list(window))].sum() / WH_PER_KWH),
        "E_unmet_kWh": float(sum(r["Q_unmet_Wh"] for r in rows) / WH_PER_KWH),
        "Q_collector_kWh": float(sum(r["Q_coll_Wh"] for r in rows) / WH_PER_KWH),
        "shield_water_h": float(sum(r["shield_water_s"] for r in rows) / 3600.0),
        "shield_pcm_h": float(sum(r["shield_pcm_s"] for r in rows) / 3600.0),
        "hours_over_limit": float(sum(r["over_limit_s"] for r in rows) / 3600.0),
        "n_hard_violations": int(sum(r["n_hard_violations"] for r in rows)),
        "max_water_C": float(max(r["max_water_C"] for r in rows)),
        "max_pcm_C": float(max(r["max_pcm_C"] for r in rows)),
        "bypass_hours": int((actions == 0).sum()),
        # a controller can always avoid the shield by bypassing just below the guard, so shield hours alone can be gamed:
        # these report how long the store stays near the limits and how much sun is turned away (plan 8.5 honesty)
        "sun_bypass_h": int(sum(1 for r in rows if r["action"] == 0 and r["loop_available"])),
        "hours_top_ge_70C": int(sum(1 for r in rows if r["T_top_max"] >= 70.0)),
        "hours_pcm_ge_60C": int(sum(1 for r in rows if r["T_pcm_max"] >= 60.0)),
        "n_switches": int((np.diff(actions) != 0).sum()) if len(actions) > 1 else 0,
        **hygiene(rows),
    }
    out["shield_h"] = out["shield_water_h"] + out["shield_pcm_h"]
    return out
