"""
Acceptance run with the BASELINE controller (constant 0.030 kg/s, collector on by the kernel's own rule),
37.5 s, three anchors, PCM minus water-only twin - the definition behind the sealed numbers.

The 137.3 / 122.4 / 134.0 kWh/yr figures were measured on 2006-2010, which Objective 3 must never load.
So the check here is (a) the SELECT years 2020-21 against the contract's own select-year values (same years,
same definition: should agree closely) and (b) the same gains against the sealed test means within the
core repeatability band. Usage: python -m o3c.acceptance
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from o3c import plant as P

OUT = P.ROOT / "results_o3c"


def _one(job):
    regime, year, anchor, water = job
    r = P.run_year(regime, year, P.FLOW_NOMINAL, water_only=water, anchor=anchor, dt=P.DT_CONFIRM)
    return {"regime": regime, "year": year, "anchor": anchor, "water": water, **r}


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [(r, y, a, False) for r in (0, 1, 2) for y in P.VALIDATE_YEARS for a in P.ANCHORS]
    jobs += [(r, y, "center", True) for r in (0, 1, 2) for y in P.VALIDATE_YEARS]
    with ProcessPoolExecutor(10) as ex:
        df = pd.DataFrame(list(ex.map(_one, jobs)))
    df.to_csv(OUT / "acceptance_runs.csv", index=False)
    rows = []
    for r in (0, 1, 2):
        d = P.design_of(r)
        pcm = df[(df.regime == r) & ~df.water].groupby("year").mean(numeric_only=True)
        tw = df[(df.regime == r) & df.water].set_index("year")
        gain = float((pcm.g_window - tw.g_window).mean())
        over = float((pcm.shield_h - tw.shield_water_h).mean())
        sel = d["select_years_2020_2021"]
        band = d["repeatability_band"]["core_kWh"]
        test = d["one_shot_test_2006_2010"]["gain_mean_kWh"]
        rows.append({"regime": r, "gain_stepper_2020_21": gain, "gain_contract_2020_21": sel["g_window_mean_kWh"],
                     "diff_kWh": gain - sel["g_window_mean_kWh"], "overheat_stepper_h": over,
                     "overheat_contract_h": sel["d_overheat_mean_h"], "sealed_test_gain": test, "core_band": band,
                     "within_band_of_sealed_test": abs(gain - test) <= band,
                     "over_limit_h": float(df[df.regime == r].over_limit_h.max()),
                     "max_residual_pct": float(df[df.regime == r].residual_pct.max())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "acceptance_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
