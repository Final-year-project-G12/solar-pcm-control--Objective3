"""
scripts/l16_test.py -- L16 (O3-9): the ONE-SHOT confirmatory test on 2006-2010, then the report-only years 2024-2025.

  --confirm-run-once   acquires the O3 test lock (results/common100L_<plant hash>/o3_test.lock; a second attempt fails closed),
                       fingerprint = l15/selection_record.json's fingerprint; workers JOIN the run. Every regime, year, at
                       18.75 s with the 50 C twin: the released policy (as deployed) and B0, B1*, B2* for the three reset
                       states; B3 MPC and the near-oracle (both objectives) for fully_solid (declared here, before the lock).
                       -> l16/test_2006_2010.csv
  --resume-run         only after a crash INSIDE the locked run: continues that run (same run id / fingerprint / inputs),
                       skipping every job already written to l16/test_jobs/; refuses once test_2006_2010.csv exists
  --report-years       2024-2025, after the lock, same controllers, labelled project-exposed -> l16/report_2024_2025.csv
Exposure (plan 1.5, 7.2): 2006-2010 was used by O2 twice and by the old O3 test (o3c/roles.EXPOSURE, written into the lock).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                       # noqa: E402
from o3c import roles                              # noqa: E402
from o3c.jobs import RESET, run_many, stamp        # noqa: E402

OUT = roles.RESULTS / "l16"
L11 = roles.RESULTS / "l11"
SEL = roles.RESULTS / "l15" / "selection_record.json"
DT = float(br.load_config()["time_step_s"]["select_and_test"])


HOURLY_COLS = ["hour_index", "hour_of_day", "GHI_Wm2", "T_amb_C", "action", "loop_available", "T_top", "T_bottom", "T_mean",
               "T_pcm", "f_melt", "T_top_min", "Q_coll_Wh", "Q_load_Wh", "Q_load_net_Wh", "Q_loss_Wh", "Q_pcm_Wh", "Q_unmet_Wh",
               "Edel_Wh", "E_stored_kWh", "draw_kg", "shield_water_s", "shield_pcm_s", "over_limit_s"]


def save_hourly(ep, path):
    from o3c.episode import initial_record
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(ep.rows)[HOURLY_COLS]
    df.insert(1, "local_date", ep.weather["local_date"].astype(str).to_numpy()[:len(df)])
    df["GHI_clearsky_Wm2"] = ep.ghi_cs[:len(df)]
    fc = ep.forecaster
    if getattr(fc, "mode", "") == "anen":            # the 1-h-ahead forecast band issued for each hour (plan M3)
        q10 = np.r_[np.nan, fc.fc["q10"][:-1, 0]]
        q90 = np.r_[np.nan, fc.fc["q90"][:-1, 0]]
        mean = np.r_[np.nan, fc.fc["mean"][:-1, 0]]
        df["fc_mean_Wm2"], df["fc_q10_Wm2"], df["fc_q90_Wm2"] = mean[:len(df)], q10[:len(df)], q90[:len(df)]
    df["E_stored_initial_kWh"] = initial_record(ep.case)["E_stored_kWh"]     # constant column: for the energy closure
    df.to_csv(path, index=False)


def eval_job(j):
    import time
    from o3c.controllers import FixedActions, make
    from o3c.deploy import Deployed
    from o3c.env import load_prereg
    from o3c.episode import Episode, run
    from o3c.oracle import near_oracle
    from o3c.policies import SB3Controller
    t0 = time.time()
    if j["role"] == "test":
        roles.join_o3_test_lock(j["run_id"])
    else:
        roles.attach_existing_lock(j["fingerprint"])
    k, y = j["regime"], j["year"]
    w = roles.load_weather(k, y, j["role"])
    c = j["controller"]
    if c["kind"] == "policy":
        ctl = Deployed(SB3Controller(c["algo"], str(roles.RESULTS / c["model"]), k, c["regime_context"]),
                       ood_z=load_prereg()["deployment"]["ood_z"])
    elif c["kind"].startswith("oracle_"):
        ctl = FixedActions(near_oracle(k, w, c["kind"].split("_")[1], initial_pcm_state=RESET[j["reset"]]))
    else:
        ctl = make(c["kind"], c.get("params"))
    ep = run(ctl, Episode(k, w, DT, initial_pcm_state=RESET[j["reset"]], forecast="anen", secondary=True))
    if j["reset"] == "fully_solid":           # hourly records for MATLAB M3 (the test is never re-run to make figures)
        save_hourly(ep, OUT / "hourly" / f"{j['role']}_r{k}_{y}_{c['name']}.csv")
    out = {kk: v for kk, v in j.items() if kk != "controller"}
    return {**out, "controller": c["name"], **ep.summary(), "n_failsafe": getattr(ctl, "n_failsafe", 0),
            "n_ood": getattr(ctl, "n_ood", 0), **stamp(), "wall_s": round(time.time() - t0, 1)}


WORKERS = 4                                  # page-file limit: each worker that loads torch commits ~1 GB


def job_file(j):
    return OUT / f"{j['role']}_jobs" / f"r{j['regime']}_{j['year']}_{j['reset']}_{j['controller']['name']}.json"


def eval_job_saved(j):
    """Each finished job is written at once, so a crash inside the one locked run loses nothing and --resume-run continues
    the same run (it never repeats a finished job)."""
    r = eval_job(j)
    f = job_file(j)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r, default=float))
    return r


def controllers(sel, k):
    b1 = json.loads((L11 / "b1_selected.json").read_text())[str(k)]["params"]
    b2 = json.loads((L11 / "b2_selected.json").read_text())[str(k)]["params"]
    full = [{"kind": "B0", "name": "B0"}, {"kind": "B1", "name": "B1", "params": b1}, {"kind": "B2", "name": "B2", "params": b2}]
    r = sel["regimes"][str(k)]
    if r["policy"] != "B0":
        full.insert(0, {"kind": "policy", "name": f"policy_{r['policy']}", "algo": r["algo"], "model": r["model"],
                        "regime_context": r["regime_context"]})
    x = sel.get("exploratory", {}).get(str(k))
    if x:                                     # addendum test_rule: same one-shot run, separate labelled column
        full.append({"kind": "policy", "name": f"explore{x['addendum']}_{x['policy']}", "algo": x["algo"], "model": x["model"],
                     "regime_context": False})
    solid_only = [{"kind": "B3", "name": "B3"}, {"kind": "oracle_shield", "name": "oracle_shield"},
                  {"kind": "oracle_del", "name": "oracle_del"}]
    return full, solid_only


def jobs(role, years, extra):
    sel = json.loads(SEL.read_text())
    js = []
    for k in range(4):
        full, solid = controllers(sel, k)
        for y in years:
            for r in RESET:
                for c in full + (solid if r == "fully_solid" else []):
                    js.append({"regime": k, "year": y, "role": role, "reset": r, "controller": c, **extra})
    return js, sel


def verify_selection(sel):
    body = json.dumps({k: v for k, v in sel.items() if k != "fingerprint_sha256"}, sort_keys=True)
    if hashlib.sha256(body.encode()).hexdigest() != sel["fingerprint_sha256"]:
        sys.exit("selection_record.json was modified after it was signed")
    for k, r in sel["regimes"].items():
        if r["policy"] != "B0" and hashlib.sha256((roles.RESULTS / r["model"]).read_bytes()).hexdigest() != r["model_sha256"]:
            sys.exit(f"model of regime {k} changed after selection")
    for k, r in sel.get("exploratory", {}).items():
        if hashlib.sha256((roles.RESULTS / r["model"]).read_bytes()).hexdigest() != r["model_sha256"]:
            sys.exit(f"exploratory model of regime {k} changed after selection")


def main():
    br.verify_contract()
    OUT.mkdir(parents=True, exist_ok=True)
    sel = json.loads(SEL.read_text())
    verify_selection(sel)
    if "--confirm-run-once" in sys.argv or "--resume-run" in sys.argv:
        run_id = "o3test_" + sel["fingerprint_sha256"][:12]
        files = sorted(roles.weather_path(k, y) for k in range(4) for y in roles.years_for("test"))
        manifest = hashlib.sha256("".join(f"{f.name}:{br.sha256_file(f)}\n" for f in files).encode()).hexdigest()
        if "--confirm-run-once" in sys.argv:
            roles.acquire_o3_test_lock(run_id, sel["fingerprint_sha256"], str(SEL.relative_to(roles.RESULTS)), manifest)
        else:                     # continue the SAME locked run after a crash: same run id, fingerprint and inputs, no re-runs
            rec = json.loads(roles.LOCK_PATH.read_text())
            if (rec["run_id"], rec["fingerprint"], rec["input_manifest_sha256"]) != (run_id, sel["fingerprint_sha256"], manifest):
                sys.exit("--resume-run: the lock belongs to a different run")
            if (OUT / "test_2006_2010.csv").exists():
                sys.exit("--resume-run: the test run already completed")
        js, _ = jobs("test", roles.years_for("test"), {"run_id": run_id})
        out = OUT / "test_2006_2010.csv"
    elif "--report-years" in sys.argv:
        js, _ = jobs("report", roles.years_for("report"), {"fingerprint": sel["fingerprint_sha256"]})
        out = OUT / "report_2024_2025.csv"
    else:
        sys.exit("pass --confirm-run-once (2006-2010 may only ever be run one time) or --report-years")
    todo = [j for j in js if not job_file(j).exists()]
    print(len(js), "runs,", len(js) - len(todo), "already done in this run,", len(todo), "to run", flush=True)
    run_many(todo, WORKERS, fn=eval_job_saved)
    rows = [json.loads(job_file(j).read_text()) for j in js]
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


if __name__ == "__main__":
    main()
