"""
scripts/l11_baselines.py -- L11 step 1: baselines on the validation years 2020-2021 at the report step (18.75 s).

  grid    B0 and the B1 / B2 threshold grids (configs baselines.*), fully_solid start; B2's B1 part is the tuned B1
  select  the tuning rule (configs baselines.tuning_rule) per regime -> b1_selected.json, b2_selected.json
  final   B0, B1*, B2*, B4 for every regime, year and reset state, with the 50 C secondary twin -> baselines_validate.csv
Usage: python scripts/l11_baselines.py grid|select|final
No train-role fitting happens here; no test or report year is loaded.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                         # noqa: E402
from o3c import roles                                # noqa: E402
from o3c.jobs import RESET, run_many                 # noqa: E402

OUT = roles.RESULTS / "l11"
YEARS = roles.years_for("validate")
DT = float(br.load_config()["time_step_s"]["select_and_test"])
WORKERS = 6


def job(regime, year, ctl, reset="fully_solid", secondary=False):
    return {"regime": regime, "year": year, "role": "validate", "dt_s": DT, "reset": reset, "controller": ctl,
            "episode": {"initial_pcm_state": RESET[reset], "secondary": secondary}}


def grid():
    g = br.load_config()["baselines"]
    jobs = []
    for k in range(4):
        pcm = br.installed_design(k)["pcm"] is not None
        for y in YEARS:
            jobs.append(job(k, y, {"kind": "B0", "name": "B0"}))
            for tt, tp in itertools.product(g["b1_grid"]["theta_top_C"], g["b1_grid"]["theta_pcm_C"] if pcm else [62]):
                jobs.append(job(k, y, {"kind": "B1", "name": "B1", "params": {"theta_top_C": tt, "theta_pcm_C": tp}}))
    rows = run_many(jobs, WORKERS)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "b1_grid_validate.csv", index=False)


def _annual(df):
    return df.groupby(["regime", "params"]).agg(E=("E_del_annual_kWh", "mean"), S=("shield_h", "mean"),
                                                 H=("hyg_share_days", "mean")).reset_index()


def _select(grid_df, b0):
    """Tuning rule: largest shield cut with delivery >= 95 % of B0 and hygiene >= B0 - 0.05; otherwise the B0-like setting."""
    out = {}
    a = _annual(grid_df)
    for k, g in a.groupby("regime"):
        e0, h0 = b0.loc[k, "E"], b0.loc[k, "H"]
        ok = g[(g.E >= 0.95 * e0) & (g.H >= h0 - 0.05)]
        pick = (ok.sort_values(["S", "E"], ascending=[True, False]).iloc[0] if len(ok)
                else g.sort_values("E", ascending=False).iloc[0])
        out[int(k)] = {"params": eval(pick.params), "E_del_annual_kWh": float(pick.E), "shield_h": float(pick.S),
                       "hyg_share_days": float(pick.H), "B0_E": float(e0), "B0_shield_h": float(b0.loc[k, "S"]),
                       "B0_hyg": float(h0), "n_feasible": int(len(ok))}
    return out


def b2_grid(b1):
    g = br.load_config()["baselines"]["b2_grid"]
    jobs = []
    for k in range(4):
        pcm = br.installed_design(k)["pcm"] is not None
        for y in YEARS:
            for off, gh in itertools.product(g["theta_pre_offset_K"], g["ghi_ahead_Wm2"]):
                p = {**b1[k]["params"], "ghi_ahead_Wm2": gh, "horizon_h": g["horizon_h"]}
                if pcm:
                    p["theta_pcm_pre_C"] = float(b1[k]["params"]["theta_pcm_C"]) - off
                else:
                    p["theta_top_pre_C"] = float(b1[k]["params"]["theta_top_C"]) - off
                jobs.append(job(k, y, {"kind": "B2", "name": "B2", "params": p}))
    rows = run_many(jobs, WORKERS)
    pd.DataFrame(rows).to_csv(OUT / "b2_grid_validate.csv", index=False)


def select():
    df = pd.read_csv(OUT / "b1_grid_validate.csv")
    b0 = df[df.controller == "B0"].groupby("regime").agg(E=("E_del_annual_kWh", "mean"), S=("shield_h", "mean"),
                                                        H=("hyg_share_days", "mean"))
    b1 = _select(df[df.controller == "B1"], b0)
    (OUT / "b1_selected.json").write_text(json.dumps(b1, indent=1))
    if not (OUT / "b2_grid_validate.csv").exists():
        b2_grid(b1)
    b2 = _select(pd.read_csv(OUT / "b2_grid_validate.csv"), b0)
    (OUT / "b2_selected.json").write_text(json.dumps(b2, indent=1))
    for k in range(4):
        print(k, "B1", b1[k]["params"], round(b1[k]["E_del_annual_kWh"] / b1[k]["B0_E"], 4), round(b1[k]["shield_h"], 1),
              "| B2", round(b2[k]["E_del_annual_kWh"] / b2[k]["B0_E"], 4), round(b2[k]["shield_h"], 1))


def final():
    b1 = {int(k): v for k, v in json.loads((OUT / "b1_selected.json").read_text()).items()}
    b2 = {int(k): v for k, v in json.loads((OUT / "b2_selected.json").read_text()).items()}
    jobs = []
    for k in range(4):
        for y in YEARS:
            for r in RESET:
                for ctl in ({"kind": "B0", "name": "B0"}, {"kind": "B1", "name": "B1", "params": b1[k]["params"]},
                            {"kind": "B2", "name": "B2", "params": b2[k]["params"]}, {"kind": "B4", "name": "B4", "seed": 0}):
                    jobs.append(job(k, y, ctl, r, secondary=True))
    rows = run_many(jobs, WORKERS)
    pd.DataFrame(rows).to_csv(OUT / "baselines_validate.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["grid", "select", "final"])
    a = ap.parse_args()
    br.verify_contract()
    {"grid": grid, "select": select, "final": final}[a.stage]()
