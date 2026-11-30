"""
scripts/l11_band.py -- L11 step 5 / D4: the O3 repeatability band on controller - B0 differences.

O2's recipe (wp6_band.csv: band = root-sum-square of the terms), applied to Delta = controller - B0 for the tuned B1 and two
fixed rule settings (configs band.controllers), on 2020-2021 at 18.75 s, fully_solid start:
  sd_year_se  SD over the two validation years of the nominal Delta / sqrt(2)
  d_dt        |Delta(9.375 s) - Delta(18.75 s)|
  d_nodes     |Delta(20 nodes) - Delta(10 nodes)|
  d_anchor    |Delta(bottom / top anchor) - Delta(centre)|        (O3 replaces O2's PCM-property term: O3 cannot change the PCM)
  d_member    |Delta(member point) - Delta(medoid)|, 2019 (the only role with member weather)
  d_demand    |Delta(demand x0.8 / x1.2) - Delta(nominal)|
  d_mains     |Delta(mains -2 / +2 K) - Delta(nominal)|
each averaged over the controllers, years and both signs. Metrics: annual and window delivery (kWh), shield hours, hygiene
share. Writes l11/o3_band.csv and l11/o3_band_runs.csv. Frozen once written (plan L11 step 5).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                         # noqa: E402
from o3c import roles                                # noqa: E402
from o3c.jobs import run_many                        # noqa: E402

OUT = roles.RESULTS / "l11"
DT = float(br.load_config()["time_step_s"]["select_and_test"])
METRICS = ["E_del_annual_kWh", "E_del_window_kWh", "shield_h", "hyg_share_days"]


def controllers(k):
    b1 = json.loads((OUT / "b1_selected.json").read_text())[str(k)]["params"]
    fixed = [{"theta_top_C": 68.0, "theta_pcm_C": 60.0}, {"theta_top_C": 66.0, "theta_pcm_C": 59.0}]
    if br.installed_design(k)["pcm"] is None:
        fixed = [{"theta_top_C": 68.0, "theta_pcm_C": 62.0}, {"theta_top_C": 66.0, "theta_pcm_C": 62.0}]
    return [("B0", {"kind": "B0", "name": "B0"})] + [(f"C{i}", {"kind": "B1", "name": "B1", "params": p})
                                                     for i, p in enumerate([b1] + fixed)]


def configs(k):
    c = br.load_config()["band"]
    out = [("nominal", 0, {}, DT)]
    out += [("dt", 0, {}, float(c["dt_fine_s"])), ("nodes", 0, {"n_nodes": int(c["nodes_fine"])}, DT)]
    if br.installed_design(k)["pcm"] is not None and br.installed_design(k)["arrangement"] != "radial":
        out += [("anchor", i, {"stack_anchor": a}, DT) for i, a in enumerate(c["anchors"])]
    out += [("demand", i, {"demand_scale": float(f)}, DT) for i, f in enumerate(c["demand_factors"])]
    m0 = br.mains_C(k)
    out += [("mains", i, {"mains_override_C": m0 + float(o)}, DT) for i, o in enumerate(c["mains_offsets_C"])]
    return out


def jobs():
    js = []
    my = int(br.load_config()["band"]["member_year"])
    for k in range(4):
        for cname, ctl in controllers(k):
            for term, i, ep, dt in configs(k):
                for y in roles.years_for("validate"):
                    js.append({"regime": k, "year": y, "role": "validate", "dt_s": dt, "term": term, "variant": i,
                               "cname": cname, "controller": ctl, "episode": {"initial_pcm_state": "solid", **ep}})
            for j, pt in enumerate([None] + roles.member_points(k)):
                js.append({"regime": k, "year": my, "role": "train", "dt_s": DT, "term": "member", "variant": j,
                           "point": pt, "cname": cname, "controller": ctl, "episode": {"initial_pcm_state": "solid"}})
    return js


def band(runs: pd.DataFrame) -> pd.DataFrame:
    r = runs.copy()
    b0 = r[r.cname == "B0"].set_index(["regime", "year", "term", "variant"])[METRICS]
    c = r[r.cname != "B0"].set_index(["regime", "year", "term", "variant", "cname"])[METRICS]
    d = c - b0.reindex(c.index.droplevel("cname")).to_numpy()          # Delta = controller - B0, same year / term / variant
    d = d.reset_index()
    rows = []
    for k, g in d.groupby("regime"):
        nom = g[g.term == "nominal"].set_index(["year", "cname"])[METRICS]
        row = {"regime": k}
        for m in METRICS:
            terms = {"sd_year_se": float(nom[m].groupby("cname").std(ddof=1).mean() / np.sqrt(2))}
            for t in ["dt", "nodes", "anchor", "demand", "mains"]:
                gt = g[g.term == t]
                if not len(gt):
                    terms[f"d_{t}"] = 0.0
                    continue
                diff = gt.set_index(["year", "cname", "variant"])[m] - nom[m].reindex(
                    gt.set_index(["year", "cname"]).index).to_numpy()
                terms[f"d_{t}"] = float(np.abs(diff).mean())
            gm = g[g.term == "member"].set_index(["cname", "variant"])[m]
            med = gm.xs(0, level="variant")
            mem = gm[gm.index.get_level_values("variant") > 0]
            terms["d_member"] = float(np.abs(mem - med.reindex(mem.index.get_level_values("cname")).to_numpy()).mean())
            bnd = float(np.sqrt(sum(v ** 2 for v in terms.values())))
            rows.append({"regime": k, "metric": m, **terms, "band": bnd})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    br.verify_contract()
    js = jobs()
    print(len(js), "runs", flush=True)
    runs = pd.DataFrame(run_many(js, 6))
    runs.to_csv(OUT / "o3_band_runs.csv", index=False)
    b = band(runs)
    b.to_csv(OUT / "o3_band.csv", index=False)
    print(b[["regime", "metric", "band"]].to_string())
