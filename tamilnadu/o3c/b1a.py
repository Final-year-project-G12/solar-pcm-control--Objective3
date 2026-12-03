"""
B1a: the same guard rule as B1, re-tuned over ALL THREE stack anchors (B1 was tuned on the centre anchor only,
while the learners trained on random anchors). Same validate years, same acceptance rule, 150 s.
python -m o3c.b1a
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from o3c import plant as P
from o3c.controllers import Rule


def _one(job):
    regime, year, anchor, base, thr = job
    ctl = P.FLOW_NOMINAL if thr > 900 else Rule(mode="guard", low=base, high=0.010, t_thr=thr)
    return {"regime": regime, "year": year, "anchor": anchor, "base": base, "thr": thr,
            **P.run_year(regime, year, ctl, anchor=anchor)}


def main():
    out = P.ROOT / "results_o3c"
    grid = list(itertools.product((0.015, 0.020, 0.025, 0.030, 0.040, 0.050), (55.0, 60.0, 63.0, 65.0, 68.0, 70.0)))
    grid.append((0.030, 999.0))                                                      # B0
    jobs = [(r, y, a, b, t) for r in (0, 1, 2) for y in P.VALIDATE_YEARS for a in P.ANCHORS for b, t in grid]
    with ProcessPoolExecutor(5) as ex:
        df = pd.DataFrame(list(ex.map(_one, jobs, chunksize=4)))
    df.to_csv(out / "b1a_grid.csv", index=False)
    g = df.groupby(["regime", "base", "thr"]).agg(g_annual=("g_annual", "mean"), shield_h=("shield_h", "mean"),
                                                  over=("over_limit_h", "sum")).reset_index()
    best = {}
    for r in (0, 1, 2):
        b0 = g[(g.regime == r) & (g.thr > 900)].iloc[0]
        s = g[(g.regime == r) & (g.thr < 900)]
        w = s[(s.g_annual >= 0.95 * b0.g_annual) & (s.over == 0)].sort_values("shield_h").iloc[0]
        best[str(r)] = {"base": float(w.base), "thr": float(w.thr), "delivery_vs_b0": float(w.g_annual / b0.g_annual),
                        "shield_cut": float(1 - w.shield_h / b0.shield_h)}
    (out / "b1a_selected.json").write_text(json.dumps(best, indent=1))
    print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
