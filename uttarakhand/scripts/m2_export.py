"""
scripts/m2_export.py -- MATLAB checkpoint M2 (plan: after L14), export side.

Per regime, validation year 2021 (the year O2's M1 used), 18.75 s, fully_solid, AnEn: three tanks side by side
  water_only_B0   the same-flow water-only twin under always-charge
  installed_B0    the installed design (PCM in regimes 0-2) under always-charge
  installed_drl   the installed design under the best DRL candidate of L15 (the selected one; if no candidate was accepted in
                  that regime, the candidate with the largest median validation shield cut, labelled 'not accepted')
Writes results/.../m2_matlab/hourly_r<k>_<case>.csv (the kernel's hourly records) and summary.csv (Python's own numbers:
annual and window delivery at 45 C, shield hours, hygiene share, stored energy at the start, residual). MATLAB (matlab/
m2_checkpoint.m) recomputes everything from the hourly records and compares.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                         # noqa: E402
from o3c import roles                                # noqa: E402

OUT = roles.RESULTS / "m2_matlab"
L14 = roles.RESULTS / "l14"
DT = float(br.load_config()["time_step_s"]["select_and_test"])


def candidate(k):
    sel = pd.read_csv(roles.RESULTS / "l15" / "selection.csv")
    g = sel[sel.regime == k].dropna(subset=["median_seed"])
    if "exploratory" in g:                   # the confirmatory candidates only (addendum A1 is reported apart)
        g = g[~g.exploratory.astype(bool)]
    acc = g[g.clears_band]
    pick = (acc if len(acc) else g).sort_values("median_cut_h", ascending=False).iloc[0]
    tag, algo = pick.cid.split("_", 1)
    d = L14 / tag / algo / ("rall" if tag == "sharingB" else f"r{k}") / f"seed{int(pick.median_seed)}"
    return {"algo": algo, "tag": tag, "path": str(d / "best_model.zip"), "accepted": bool(pick.clears_band),
            "cid": pick.cid, "seed": int(pick.median_seed)}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from l16_test import save_hourly
    from o3c.controllers import B0AlwaysOn
    from o3c.deploy import Deployed
    from o3c.env import load_prereg
    from o3c.episode import Episode, initial_record, run
    from o3c.policies import SB3Controller
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(4):
        w = roles.load_weather(k, 2021, "validate")
        c = candidate(k)
        cases = {"water_only_B0": (B0AlwaysOn(), {"water_only": True}), "installed_B0": (B0AlwaysOn(), {}),
                 "installed_drl": (Deployed(SB3Controller(c["algo"], c["path"], k, c["tag"] == "sharingB"),
                                            ood_z=load_prereg()["deployment"]["ood_z"]), {})}
        for name, (ctl, kw) in cases.items():
            ep = run(ctl, Episode(k, w, DT, initial_pcm_state="solid", forecast="anen", **kw))
            save_hourly(ep, OUT / f"hourly_r{k}_{name}.csv")
            s = ep.summary()
            rows.append({"regime": k, "case": name, "controller": "B0" if "B0" in name else f"{c['algo']} ({c['cid']}, seed "
                         f"{c['seed']}{'' if c['accepted'] else ', not accepted'})", "pcm": br.installed_design(k)["pcm"] or "",
                         "E_del45_annual_kWh": s["E_del_annual_kWh"], "E_del45_window_kWh": s["E_del_window_kWh"],
                         "shield_h": s["shield_h"], "hyg_share_days": s["hyg_share_days"],
                         "E_stored_initial_kWh": initial_record(ep.case)["E_stored_kWh"], "residual_pct": s["residual_pct"]})
            print(k, name, round(s["E_del_annual_kWh"], 1), round(s["shield_h"], 1), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    br.verify_contract()
    main()
