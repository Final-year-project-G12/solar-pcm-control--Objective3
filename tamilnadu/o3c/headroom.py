"""
H2 headroom gate, run BEFORE any learning. On the validate years (2020-21), 150 s, centre anchor:
  1. constant flows over the whole envelope;
  2. a small grid of rule controllers (flow follows irradiance / flow drops when the tank is near the guard);
  3. a near-oracle: perfect knowledge, per day choose the best of 5^3 = 125 three-block flow schedules
     (06-10, 10-14, 14-18 local; night flow is irrelevant) by exhaustive search from the true state,
     scored with the day's delivery MINUS lambda x shield hours, plus the stored energy carried over.
Usage: python -m o3c.headroom [--oracle]
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from o3c import plant as P
from o3c.controllers import Rule

OUT = P.ROOT / "results_o3c"
LEVELS = (0.010, 0.020, 0.030, 0.040, 0.050)


def _const(job):
    regime, year, flow = job
    return {"kind": "constant", "name": f"{flow:.3f}", "regime": regime, "year": year,
            **P.run_year(regime, year, float(flow))}


def _rule(job):
    regime, year, kw = job
    return {"kind": "rule", "name": Rule(**kw).name, "regime": regime, "year": year,
            **P.run_year(regime, year, Rule(**kw))}


def _oracle(job):
    regime, year = job
    st = P.Stepper(regime, year)
    tot = P.Totals()
    scheds = list(itertools.product(LEVELS, repeat=3))

    def flow_at(hod, s):
        return s[0] if hod < 10 else (s[1] if hod < 14 else s[2])

    day_start = 0
    while day_start < st.n:
        n = min(24, st.n - day_start)
        i0, T0, h0 = st.i, st.T.copy(), st.h.copy()
        best, best_s = -1e18, scheds[0]
        for s in scheds:
            st.reset(i0, T0, h0)
            val = 0.0
            for _ in range(n):
                hod = int(st.y["hod"][st.i])
                o = st.step(flow_at(hod, s))
                val += o["edel_kWh"] - LAMBDA_ORACLE * (o["shield_water_h"] + o["shield_pcm_h"])
            # value of heat left in the tank at the end of the day (sensible, above 45 C)
            val += 0.5 * float(np.sum(st.s["m_w"] * np.maximum(st.T - 45.0, 0.0))) * 4180.0 / 3.6e6
            if val > best:
                best, best_s = val, s
        st.reset(i0, T0, h0)
        for _ in range(n):
            tot.add(st.step(flow_at(int(st.y["hod"][st.i]), best_s)))
        day_start += n
    return {"kind": "near_oracle", "name": f"lambda={LAMBDA_ORACLE}", "regime": regime, "year": year, **tot.result()}


LAMBDA_ORACLE = 0.10      # kWh of delivery per shield hour avoided (same exchange as o3c.reward.LAMBDA)


def rule_grid():
    out = []
    for lo, hi, g in itertools.product((0.015, 0.030), (0.030, 0.050), (200.0, 500.0)):
        out.append(dict(mode="ghi", low=lo, high=hi, ghi_thr=g))
    for cool, thr, base in itertools.product((0.010, 0.050), (62.0, 68.0), (0.030, 0.050)):
        out.append(dict(mode="guard", low=base, high=cool, t_thr=thr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    years = P.VALIDATE_YEARS
    with ProcessPoolExecutor(10) as ex:
        if a.oracle:
            rows = list(ex.map(_oracle, [(r, y) for r in (0, 1, 2) for y in years]))
            pd.DataFrame(rows).to_csv(OUT / "headroom_oracle.csv", index=False)
        else:
            cj = [(r, y, f) for r in (0, 1, 2) for y in years for f in np.round(np.arange(0.010, 0.0501, 0.005), 3)]
            rj = [(r, y, kw) for r in (0, 1, 2) for y in years for kw in rule_grid()]
            rows = list(ex.map(_const, cj)) + list(ex.map(_rule, rj))
            pd.DataFrame(rows).to_csv(OUT / "headroom_rules.csv", index=False)
    df = pd.DataFrame(rows)
    g = df.groupby(["regime", "kind", "name"])[["g_annual", "g_window", "shield_h", "over_limit_h", "unmet"]].mean()
    for r in (0, 1, 2):
        print(f"--- regime {r}: best by shield hours / by delivery")
        s = g.loc[r]
        print(s.sort_values("shield_h").head(5).round(2).to_string())
        print(s.sort_values("g_annual", ascending=False).head(4).round(2).to_string())


if __name__ == "__main__":
    main()
