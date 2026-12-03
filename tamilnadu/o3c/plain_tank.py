"""
Post-hoc comparison against the PLAIN (water-only, no PCM) twin tank. Added after the pre-registered final run;
it changes no controller. Plain tank at constant 0.030 kg/s and under the B1 rule, 37.5 s.  python -m o3c.plain_tank
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from o3c import plant as P
from o3c.evaluate import controller

OUT = P.ROOT / "results_o3c"


def _one(job):
    regime, year, name = job
    kind = "b0" if name == "Plain tank" else "b1"
    r = P.run_year(regime, year, controller({"kind": kind}, regime), water_only=True, dt=P.DT_CONFIRM)
    return {"regime": regime, "year": year, "controller": name, **r}


def main():
    years = {"final 2022-23": P.FINAL_YEARS, "validate 2020-21": P.VALIDATE_YEARS}
    jobs = [(r, y, n) for r in (0, 1, 2) for ys in years.values() for y in ys for n in ("Plain tank", "Plain tank + B1")]
    with ProcessPoolExecutor(4) as ex:
        twin = pd.DataFrame(list(ex.map(_one, jobs)))
    rows = []
    for period, ys in years.items():
        raw = pd.read_csv(OUT / ("final_raw.csv" if period.startswith("final") else "validate_confirm_raw.csv"))
        both = pd.concat([raw, twin[twin.year.isin(ys)]])
        m = both.groupby(["regime", "controller"])[["g_annual", "g_window", "shield_h", "over_limit_h"]].mean()
        for (r, c), v in m.iterrows():
            base = m.loc[(r, "Plain tank")]
            rows.append({"period": period, "regime": r, "controller": c, "delivered_kWh": v.g_annual,
                         "window_kWh": v.g_window, "guard_h": v.shield_h, "over_limit_h": v.over_limit_h,
                         "delivered_minus_plain_kWh": v.g_annual - base.g_annual,
                         "window_minus_plain_kWh": v.g_window - base.g_window,
                         "guard_h_minus_plain": v.shield_h - base.shield_h})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "plain_tank_comparison.csv", index=False)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
