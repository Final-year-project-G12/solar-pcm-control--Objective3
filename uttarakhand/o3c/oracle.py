"""
o3c/oracle.py
=============
Near-oracle (plan 0.1 item 1): perfect weather and demand, ENABLE/BYPASS chosen day by day by a beam search over bypass
blocks on copies of the REAL kernel state (node temperatures and capsule enthalpies). Labelled "near-oracle", not an optimum:
it searches a structured plan family greedily, day by day.

Per local day: candidate plans are all-enable, every single bypass block (start = any hour the loop can run, length from
configs near_oracle.block_lengths_h, or to the end of the day), and the best `beam` single-block plans each extended by a
second block. A plan is scored from the day's first hour to `span_to_local_hour` (09:00) next day, with the next day's hours
enabled, so a plan that empties the evening store is charged for it. Objectives (configs near_oracle.objectives):
  del     maximise span delivery at 45 C (tie: fewer shield seconds)
  shield  minimise span shield seconds subject to span delivery >= 0.95 x all-enable (tie: more delivery)
The search runs at near_oracle.search_dt_s (150 s); the chosen actions are then replayed in an Episode at the report step.
"""

from __future__ import annotations

import numpy as np

from o3c import bridge as br
from o3c.episode import Episode
from o3c.stepper import BYPASS


def _score(base, t0, t1, t_end, plan_day, demand_for_hour):
    st = base.clone()
    e = s = 0.0
    for t in range(t0, t_end):
        a = int(plan_day[t - t0]) if t < t1 else 1
        r = st.step(a, demand_for_hour(t))
        e += r["Edel_Wh"]
        s += r["shield_water_s"] + r["shield_pcm_s"]
    return e, s


def near_oracle(regime: int, weather, objective: str, demand_scale: float = 1.0, **ep_kw) -> np.ndarray:
    if objective not in ("del", "shield"):
        raise ValueError(objective)
    cfg = br.load_config()["near_oracle"]
    ep = Episode(regime, weather, cfg["search_dt_s"], forecast="perfect", demand_scale=demand_scale, **ep_kw)
    base = ep.plant
    n = ep.n_hours
    day = ep.day
    starts = np.r_[0, np.flatnonzero(np.diff(day)) + 1]
    ends = np.r_[starts[1:], n]
    hod = base.hod
    actions = np.ones(n, dtype=int)
    lengths = [int(x) for x in cfg["block_lengths_h"]]
    span_h = int(cfg["span_to_local_hour"])
    for d0, d1 in zip(starts, ends):
        nxt = np.flatnonzero((np.arange(n) >= d1) & (hod == span_h))
        t_end = int(nxt[0]) if len(nxt) else n
        avail = [t - d0 for t in range(d0, d1) if base.circ[t] > 0.5]
        L = d1 - d0
        allon = np.ones(L, dtype=int)
        if not avail:
            for t in range(d0, d1):
                base.step(1, ep.demand_for_hour(t))
            continue
        e0, s0 = _score(base, d0, d1, t_end, allon, ep.demand_for_hour)
        cands = [(allon, e0, s0)]
        seen = {allon.tobytes()}
        singles = []
        last = avail[-1] + 1
        for a0 in avail:
            for ln in lengths + [None]:
                hi = last if ln is None else min(a0 + ln, last)
                p = allon.copy()
                p[a0:hi] = BYPASS
                if p.tobytes() in seen:
                    continue
                seen.add(p.tobytes())
                e, s = _score(base, d0, d1, t_end, p, ep.demand_for_hour)
                singles.append((p, e, s))
        cands += singles

        def key(c):
            p, e, s = c
            if objective == "del":
                return (-e, s)
            return (0 if e >= 0.95 * e0 - 1e-9 else 1, s, -e)

        top = sorted(singles, key=key)[:int(cfg["beam"])]
        for p1, _, _ in top:
            for a0 in avail:
                for ln in lengths:
                    p = p1.copy()
                    hi = min(a0 + ln, last)
                    if (p[a0:hi] == BYPASS).any():
                        continue
                    p[a0:hi] = BYPASS
                    if p.tobytes() in seen:
                        continue
                    seen.add(p.tobytes())
                    e, s = _score(base, d0, d1, t_end, p, ep.demand_for_hour)
                    cands.append((p, e, s))
        best = min(cands, key=key)[0]
        actions[d0:d1] = best
        for t in range(d0, d1):
            base.step(int(best[t - d0]), ep.demand_for_hour(t))
    return actions
