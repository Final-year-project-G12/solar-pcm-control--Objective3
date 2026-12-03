"""
B1: the strongest simple rule, tuned with the SAME validate years the learners use for checkpoint choice.
Rule: flow = `low_flow` once the top node reaches `thr`, otherwise `base`.  python -m o3c.b1
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from o3c import plant as P
from o3c.controllers import Rule


def _one(job):
    regime, year, base, thr = job
    rule = Rule(mode="guard", low=base, high=0.010, t_thr=thr)
    return {"regime": regime, "year": year, "base": base, "thr": thr, **P.run_year(regime, year, rule)}


def main():
    out = P.ROOT / "results_o3c"
    grid = list(itertools.product((0.020, 0.025, 0.030, 0.040, 0.050), (55.0, 60.0, 63.0, 65.0, 68.0, 70.0)))
    jobs = [(r, y, b, t) for r in (0, 1, 2) for y in P.VALIDATE_YEARS for b, t in grid]
    jobs += [(r, y, 0.030, 999.0) for r in (0, 1, 2) for y in P.VALIDATE_YEARS]      # B0
    with ProcessPoolExecutor(10) as ex:
        df = pd.DataFrame(list(ex.map(_one, jobs)))
    df.to_csv(out / "b1_grid.csv", index=False)
    g = df.groupby(["regime", "base", "thr"])[["g_annual", "shield_h", "over_limit_h", "unmet"]].mean().reset_index()
    best = {}
    for r in (0, 1, 2):
        b0 = g[(g.regime == r) & (g.thr == 999.0)].iloc[0]
        s = g[(g.regime == r) & (g.thr < 999)]
        ok = s[(s.g_annual >= 0.95 * b0.g_annual) & (s.over_limit_h == 0)]
        w = ok.sort_values("shield_h").iloc[0]
        best[str(r)] = {"base": float(w.base), "thr": float(w.thr), "delivery_vs_b0": float(w.g_annual / b0.g_annual),
                        "shield_cut": float(1 - w.shield_h / b0.shield_h), "b0_g_annual": float(b0.g_annual),
                        "b0_shield_h": float(b0.shield_h)}
    (out / "b1_selected.json").write_text(json.dumps(best, indent=1))
    print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
