"""
scripts/l16_stress.py -- L16 step 3 (plan 8.6 / 10.4) and robustness step 6: stress cases for the released policy (as deployed)
and the rule baselines. Run on the VALIDATION years 2020-2021 (never on the test years), 18.75 s, fully_solid, AnEn.

  calibrate  the PCM-state estimator's UA_eff per PCM regime on ONE training year (2019, B0, 150 s): the grid value with the
             lowest RMSE of the estimated melt fraction -> l16/estimator.json, l16/estimator_calibration.csv
  run        every case below x {policy, B0, B1*, B2*} x regime x year -> l16/stress.csv; and the member points
             ('other locations', 2016-2019, unseen by training which used the medoid only) -> l16/stress_members.csv

Cases: nominal; forecast error sd 10 / 30 / 50 %; forecast bias +-20 %; forecast outage (no forecast); dead pyranometer (0);
stuck pyranometer (frozen at the first midday reading after hour 3000); pyranometer bias +20 %, noise 20 %, 2 h delay; stale
readings (3 h old for hours 3000-3336); mains -4 / +2 K; demand 100 / 150 / 200 L/day; collector F_R(tau alpha) x0.85; restart
after power loss at mid-year; PCM fields from the estimator instead of the simulator; out-of-distribution mains (30 C).
Caveat: the AnEn forecasts are computed from the weather file, so pyranometer bias / noise / delay reach the policy through its
own GHI reading and the smart-persistence fallback, not through the AnEn predictors.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from o3c import bridge as br                       # noqa: E402
from o3c import roles                              # noqa: E402
from o3c.jobs import run_many, stamp               # noqa: E402

OUT = roles.RESULTS / "l16"
L11 = roles.RESULTS / "l11"
SEL = roles.RESULTS / "l15" / "selection_record.json"
DT = float(br.load_config()["time_step_s"]["select_and_test"])
HOURLY_CASES = {"nominal", "pyr_noise_20", "pyr_dead", "pyr_stuck", "restart", "stale_3h"}   # for MATLAB M3 edge cases
CASES = ["nominal", "fc_err_10", "fc_err_30", "fc_err_50", "fc_bias_p20", "fc_bias_m20", "fc_outage", "pyr_dead", "pyr_stuck",
         "pyr_bias_p20", "pyr_noise_20", "pyr_delay_2h", "stale_3h", "mains_m4", "mains_p2", "demand_100", "demand_150",
         "demand_200", "collector_085", "restart", "estimator", "ood_mains_30"]


def calibrate():
    from o3c.controllers import B0AlwaysOn
    from o3c.episode import Episode, run
    from o3c.estimator import PCMEstimator
    rows, best = [], {}
    for k in range(3):
        w = roles.load_weather(k, 2019, "train")
        ep = run(B0AlwaysOn(), Episode(k, w, 150, initial_pcm_state="solid"))
        Tm = np.array([r["T_mean"] for r in ep.rows])
        f = np.array([r["f_melt"] for r in ep.rows])
        for ua in [2, 5, 10, 20, 40, 80, 160, 320, 640]:
            e = PCMEstimator(ep.case, ua)
            e.start(30.0)
            fh = []
            for t in range(len(Tm)):
                e.update(Tm[t])
                fh.append(e.fields(Tm[t])["f_melt"])
            rmse = float(np.sqrt(np.mean((np.array(fh) - f) ** 2)))
            rows.append({"regime": k, "ua_W_K": ua, "rmse_f_melt": rmse})
        g = pd.DataFrame(rows).query("regime == @k").sort_values("rmse_f_melt").iloc[0]
        best[str(k)] = {"ua_W_K": float(g.ua_W_K), "rmse_f_melt": float(g.rmse_f_melt), "calibration": "B0, 2019 (train), 150 s"}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "estimator_calibration.csv", index=False)
    (OUT / "estimator.json").write_text(json.dumps(best, indent=1))
    print(json.dumps(best, indent=1))


def case_episode(case, k, w):
    """Episode kwargs and controller wrappers for a stress case."""
    kw, wrap = {}, {}
    g = w["GHI_Wm2"].to_numpy(float)
    rng = np.random.default_rng(7)
    if case.startswith("pyr_"):
        if case == "pyr_dead":
            s = np.zeros_like(g)
        elif case == "pyr_stuck":
            i = 3000 + int(np.argmax(w["local_hour"].to_numpy()[3000:3048] == 12))
            s = g.copy()
            s[i:] = g[i]
        elif case == "pyr_bias_p20":
            s = g * 1.2
        elif case == "pyr_noise_20":
            s = np.maximum(g * (1 + rng.normal(0, 0.2, len(g))), 0)
        else:
            s = np.r_[np.zeros(2), g[:-2]]
        kw["ghi_sensor"] = s
    if case == "stale_3h":
        age = np.zeros(len(g))
        age[3000:3336] = 3.0
        wrap["age_h"] = age
    if case in ("mains_m4", "mains_p2", "ood_mains_30"):
        kw["mains_override_C"] = {"mains_m4": br.mains_C(k) - 4, "mains_p2": br.mains_C(k) + 2, "ood_mains_30": 30.0}[case]
    if case.startswith("demand_"):
        kw["demand_scale"] = float(case.split("_")[1]) / 175.0
    if case == "collector_085":
        kw["fr_tau_alpha_factor"] = 0.85
    if case == "fc_outage":
        kw["forecast"] = "none"
    if case == "estimator":
        from o3c.estimator import load_ua
        if br.installed_design(k)["pcm"] is not None:
            kw["pcm_estimator_ua"] = load_ua(k)
    return kw, wrap


def eval_job(j):
    import time
    from o3c.controllers import make
    from o3c.deploy import Deployed, NoisyForecaster, Restart
    from o3c.env import load_prereg
    from o3c.episode import Episode, run
    from o3c.policies import SB3Controller
    t0 = time.time()
    k, y, case = j["regime"], j["year"], j["case"]
    w = roles.load_weather(k, y, j["role"], point=j.get("point"))
    kw, wrap = case_episode(case, k, w)
    ep = Episode(k, w, DT, initial_pcm_state="solid", forecast=kw.pop("forecast", "anen"), **kw)
    if case.startswith("fc_err") or case.startswith("fc_bias"):
        sd = float(case.split("_")[2]) / 100 if case.startswith("fc_err") else 0.0
        bias = {"fc_bias_p20": 0.2, "fc_bias_m20": -0.2}.get(case, 0.0)
        ep.forecaster = NoisyForecaster(ep.forecaster, sd, bias, seed=11)
    c = j["controller"]
    if c["kind"] == "policy":
        inner = SB3Controller(c["algo"], str(roles.RESULTS / c["model"]), k, c["regime_context"])
        ctl = Deployed(inner, ood_z=load_prereg()["deployment"]["ood_z"], age_h=wrap.get("age_h"))
    else:
        ctl = Deployed(make(c["kind"], c.get("params")), ood_z=None, age_h=wrap.get("age_h"))
    if case == "restart":
        ctl = Restart(ctl, 4380)
    run(ctl, ep)
    inner_ctl = ctl.inner if isinstance(ctl, Restart) else ctl
    if case in HOURLY_CASES and c["kind"] in ("policy", "B0") and j["role"] == "validate":
        from l16_test import save_hourly
        f = OUT / "hourly_stress" / f"{case}_r{k}_{y}_{c['name']}.csv"
        save_hourly(ep, f)
        h = pd.read_csv(f)
        h["fallback"] = h.hour_index.isin(inner_ctl.fallback_hours).astype(int)
        h.to_csv(f, index=False)
    return {**{kk: v for kk, v in j.items() if kk != "controller"}, "controller": c["name"], **ep.summary(),
            "n_failsafe": inner_ctl.n_failsafe, "n_ood": inner_ctl.n_ood, **stamp(), "wall_s": round(time.time() - t0, 1)}


def controllers(k):
    sel = json.loads(SEL.read_text())
    b1 = json.loads((L11 / "b1_selected.json").read_text())[str(k)]["params"]
    b2 = json.loads((L11 / "b2_selected.json").read_text())[str(k)]["params"]
    cs = [{"kind": "B0", "name": "B0"}, {"kind": "B1", "name": "B1", "params": b1}, {"kind": "B2", "name": "B2", "params": b2}]
    r = sel["regimes"][str(k)]
    if r["policy"] != "B0":
        cs.insert(0, {"kind": "policy", "name": f"policy_{r['policy']}", "algo": r["algo"], "model": r["model"],
                      "regime_context": r["regime_context"]})
    x = sel.get("exploratory", {}).get(str(k))
    if x:                                        # exploratory addendum policy: stress-tested too, reported apart
        cs.append({"kind": "policy", "name": f"explore{x['addendum']}_{x['policy']}", "algo": x["algo"], "model": x["model"],
                   "regime_context": False})
    return cs


def run_all():
    js = [{"regime": k, "year": y, "role": "validate", "case": case, "controller": c}
          for k in range(4) for c in controllers(k) for case in CASES for y in roles.years_for("validate")]
    print(len(js), "stress runs", flush=True)
    pd.DataFrame(run_many(js, 6, fn=eval_job)).to_csv(OUT / "stress.csv", index=False)
    jm = [{"regime": k, "year": y, "role": "train", "case": "member", "point": p, "controller": c}
          for k in range(4) for c in controllers(k) for p in roles.member_points(k) for y in roles.years_for("train")]
    print(len(jm), "member-point runs", flush=True)
    pd.DataFrame(run_many(jm, 6, fn=eval_job)).to_csv(OUT / "stress_members.csv", index=False)


if __name__ == "__main__":
    br.verify_contract()
    OUT.mkdir(parents=True, exist_ok=True)
    {"calibrate": calibrate, "run": run_all}[sys.argv[1]]()
