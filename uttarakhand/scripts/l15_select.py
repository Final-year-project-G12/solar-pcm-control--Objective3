"""
scripts/l15_select.py -- L15 (O3-8): evaluate every candidate seed as deployed, paired block bootstrap against B0, acceptance
and selection exactly as pre-registered (l13/preregistration.json: acceptance_R12, selection_L15).

  evaluate  every <tag>/<algo>/r<k>/seed<s>/best_model.zip (tags main, sharingB) and B0, on 2020-2021 at 18.75 s, fully_solid,
            nominal, AnEn; daily records -> l15/daily/*.parquet-like CSV, l15/candidates_validate.csv
  select    acceptance per seed, eligibility per candidate (>= 3 / 5 seeds), median shield cut, the median seed's 7-day-block
            bootstrap lower bound vs band_shield_h -> l15/selection.csv, l15/refit_plan.json
  release   after the refit runs: the released model per regime (feasible refit seed with the fewest validation shield hours,
            else the original median seed) -> l15/selection_record.json (signed: SHA-256 of every model, the scaler, the
            forecaster spec, the pre-registration, the config and the contract)
Usage: python scripts/l15_select.py evaluate|select|release
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                 # noqa: E402
from o3c import roles                        # noqa: E402
from o3c.env import load_prereg              # noqa: E402
from o3c.jobs import run_many, stamp         # noqa: E402

L14 = roles.RESULTS / "l14"
OUT = roles.RESULTS / "l15"
DT = float(br.load_config()["time_step_s"]["select_and_test"])
ALG = {"ppo": "PPO", "dqn": "DQN", "sac": "SAC", "rppo": "RecurrentPPO"}


def daily(ep):
    df = pd.DataFrame(ep.rows)
    df["day"] = ep.day[:len(df)]
    df["shield_s"] = df.shield_water_s + df.shield_pcm_s
    win = set(br.load_config()["service"]["window_hours"])
    df["edel_win"] = np.where(df.hour_of_day.isin(win), df.Edel_Wh, 0.0)
    df["hyg"] = df.T_top_min >= float(br.load_config()["hygiene"]["threshold_C"])
    return df.groupby("day").agg(edel=("Edel_Wh", "sum"), edel_win=("edel_win", "sum"), shield_s=("shield_s", "sum"),
                                 hyg=("hyg", "any"), over=("over_limit_s", "sum")).reset_index()


def eval_job(j):
    from o3c.controllers import B0AlwaysOn
    from o3c.deploy import Deployed
    from o3c.episode import Episode, run
    from o3c.policies import SB3Controller
    out = []
    for y in roles.years_for("validate"):
        w = roles.load_weather(j["regime"], y, "validate")
        if j["algo"] == "B0":
            ctl = B0AlwaysOn()
        else:
            ctl = Deployed(SB3Controller(j["algo"], j["path"], j["regime"], j["ctx"], forecast=j.get("forecast", "anen")), ood_z=load_prereg()["deployment"]["ood_z"])
        ep = run(ctl, Episode(j["regime"], w, DT, initial_pcm_state="solid", forecast=j.get("forecast", "anen"),
                              secondary=True))
        s = ep.summary()
        d = daily(ep)
        d["year"] = y
        f = OUT / "daily" / f"{j['cid']}_r{j['regime']}_seed{j['seed']}_{y}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(f, index=False)
        out.append({**{k: v for k, v in j.items()}, "year": y, **s, "n_failsafe": getattr(ctl, "n_failsafe", 0),
                    "n_ood": getattr(ctl, "n_ood", 0), "daily_csv": f.name, **stamp()})
    return out


def candidates():
    js = [{"cid": "B0", "algo": "B0", "regime": k, "seed": 0, "ctx": False, "path": ""} for k in range(4)]
    for tag in ("main", "sharingB", "xA1"):          # xA1: exploratory addendum A1, reported apart, never in the plan
        for best in sorted((L14 / tag).glob("*/r*/seed*/best.json")):
            b = json.loads(best.read_text())
            if b.get("benchmark"):
                continue
            regs = range(4) if b["regime"] == "all" else [int(b["regime"])]
            for k in regs:
                js.append({"cid": f"{tag}_{b['algo']}", "algo": b["algo"], "regime": k, "seed": int(b["seed"]),
                           "ctx": b["regime"] == "all", "path": str(best.parent / "best_model.zip"), "forecast": b["forecast"]})
    return js


def cache_file(j):
    return OUT / "eval_cache" / f"{j['cid']}_r{j['regime']}_seed{j['seed']}.json"


def eval_job_cached(j):
    """One candidate seed; the result is kept on disk so an interrupted evaluation (sleep, MemoryError) resumes."""
    f = cache_file(j)
    if f.exists():
        return json.loads(f.read_text())
    out = eval_job(j)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, default=float))
    return out


def evaluate(workers=4):
    js = candidates()
    todo = [j for j in js if not cache_file(j).exists()]
    print(f"{len(js)} candidate seeds, {len(js) - len(todo)} cached, {len(todo)} to run, {workers} workers", flush=True)
    run_many(todo, workers, fn=eval_job_cached)
    rows = [r for j in js for r in json.loads(cache_file(j).read_text())]
    pd.DataFrame(rows).to_csv(OUT / "candidates_validate.csv", index=False)


def bootstrap_cut(d_b0, d_c, n=2000, block=7, seed=0):
    """Paired 7-day-block bootstrap of the shield-hour cut (B0 - candidate) in h/yr, the two validation years pooled.
    Returns (2.5 %, 97.5 %, point estimate)."""
    a = d_b0.sort_values(["year", "day"])
    b = d_c.sort_values(["year", "day"])
    diff = (a.shield_s.to_numpy() - b.shield_s.to_numpy()) / 3600.0
    n_years = a.year.nunique()
    nb = len(diff) // block
    blocks = diff[:nb * block].reshape(nb, block).sum(axis=1)
    to_year = len(diff) / (nb * block) / n_years          # resampled nb blocks -> the full record -> per year
    rng = np.random.default_rng(seed)
    bs = np.array([blocks[rng.integers(0, nb, nb)].sum() for _ in range(n)]) * to_year
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), float(diff.sum() / n_years)


def select():
    pr = load_prereg()
    c = pd.read_csv(OUT / "candidates_validate.csv")
    m = c.groupby(["cid", "algo", "regime", "seed"]).mean(numeric_only=True).reset_index()
    b0 = m[m.cid == "B0"].set_index("regime")
    rows, plan = [], []
    for (cid, k), g in m[m.cid != "B0"].groupby(["cid", "regime"]):
        p = pr["per_regime"][str(k)]
        e0, h0, w0, s0 = (b0.loc[k, "E_del_annual_kWh"], b0.loc[k, "hyg_share_days"], b0.loc[k, "E_del_window_kWh"],
                          b0.loc[k, "shield_h"])
        g = g.copy()
        g["accepted"] = ((g.hours_over_limit == 0) & (g.n_hard_violations == 0) & (g.E_del_annual_kWh >= 0.95 * e0)
                         & (g.hyg_share_days >= h0 - p["band_hyg_share"])
                         & (g.E_del_window_kWh >= w0 - p["band_E_del_annual_kWh"]))
        g["cut_h"] = s0 - g.shield_h
        acc = g[g.accepted]
        eligible = len(acc) >= 3
        med_cut = float(acc.cut_h.median()) if len(acc) else np.nan
        lo = hi = np.nan
        med_seed = None
        if len(acc):
            med_seed = int(acc.iloc[(acc.cut_h - med_cut).abs().argsort().iloc[0]].seed)
            db0 = pd.concat([pd.read_csv(OUT / "daily" / f"B0_r{k}_seed0_{y}.csv").assign(year=y) for y in roles.years_for("validate")])
            dc = pd.concat([pd.read_csv(OUT / "daily" / f"{cid}_r{k}_seed{med_seed}_{y}.csv").assign(year=y)
                            for y in roles.years_for("validate")])
            lo, hi, _ = bootstrap_cut(db0, dc)
        clears = bool(eligible and lo > p["band_shield_h"])
        rows.append({"cid": cid, "regime": k, "n_seeds": len(g), "n_accepted": len(acc), "eligible": eligible,
                     "median_cut_h": med_cut, "median_seed": med_seed, "cut_lo95": lo, "cut_hi95": hi,
                     "band_shield_h": p["band_shield_h"], "clears_band": clears,
                     "E_del_ratio_median": float((g.E_del_annual_kWh / e0).median()),
                     "hyg_median": float(g.hyg_share_days.median()), "B0_hyg": h0, "B0_shield_h": s0})
    sel = pd.DataFrame(rows)
    sel.to_csv(OUT / "selection.csv", index=False)
    sel["exploratory"] = sel.cid.str.startswith("x")
    sel.to_csv(OUT / "selection.csv", index=False)
    expl = {}
    for _, w in sel[sel.exploratory & sel.eligible].iterrows():   # addendum test_rule: the median accepted seed goes to L16
        tag, algo = w.cid.split("_", 1)
        expl[str(int(w.regime))] = {"cid": w.cid, "tag": tag, "algo": algo, "median_seed": int(w.median_seed),
                                    "clears_band": bool(w.clears_band), "median_cut_h": float(w.median_cut_h)}
    (OUT / "exploratory_plan.json").write_text(json.dumps(expl, indent=1))
    sel = sel[~sel.exploratory]
    for k in range(4):
        s = sel[(sel.regime == k) & sel.clears_band]
        if len(s):
            w = s.sort_values("median_cut_h", ascending=False).iloc[0]
            tag, algo = w.cid.split("_", 1)
            plan.append({"regime": k, "cid": w.cid, "tag": tag, "algo": algo, "median_seed": int(w.median_seed),
                         "forecast": "anen", "regime_context": tag == "sharingB"})
        else:
            plan.append({"regime": k, "cid": "B0", "note": "no candidate clears the band: B0 stays the policy (plan 8.5)"})
    (OUT / "refit_plan.json").write_text(json.dumps([p for p in plan if p["cid"] != "B0" and p["tag"] == "main"], indent=1))
    (OUT / "selection_plan.json").write_text(json.dumps(plan, indent=1))
    print(sel.round(3).to_string())
    print(json.dumps(plan, indent=1))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def release():
    from o3c import anen
    plan = json.loads((OUT / "selection_plan.json").read_text())
    rec = {"regimes": {}, "preregistration_sha256": sha(roles.RESULTS / "l13" / "preregistration.json"), **stamp(),
           "o3_config_sha256_full": br.config_hash(), "anen_spec": anen.frozen_spec(),
           "anen_spec_sha256": sha(anen.FROZEN)}
    for p in plan:
        k = p["regime"]
        if p["cid"] == "B0":
            rec["regimes"][str(k)] = {"policy": "B0", "note": p["note"]}
            continue
        model = None
        if p["tag"] == "main":
            cands = []
            for s in range(5):
                b = L14 / "refit" / p["algo"] / f"r{k}" / f"seed{s}" / "best.json"
                if b.exists():
                    j = json.loads(b.read_text())
                    if j["feasible"]:
                        cands.append((float(j["val"]["shield_h"]), s, b.parent / "best_model.zip"))
            if cands:
                model = sorted(cands)[0]
                src = "refit (2016-2019 + 2022-2023)"
        if model is None:
            d = L14 / p["tag"] / p["algo"] / (f"r{k}" if p["tag"] == "main" else "rall") / f"seed{p['median_seed']}"
            model = (None, p["median_seed"], d / "best_model.zip")
            src = "original median seed (no feasible refit seed)" if p["tag"] == "main" else "strategy B median seed"
        rec["regimes"][str(k)] = {"policy": ALG[p["algo"]], "algo": p["algo"], "cid": p["cid"], "seed": int(model[1]),
                                  "model": str(model[2].relative_to(roles.RESULTS)), "model_sha256": sha(model[2]),
                                  "source": src, "regime_context": bool(p.get("regime_context", False)),
                                  "scaler": f"l13/normalisation_r{k}.json",
                                  "scaler_sha256": sha(roles.RESULTS / "l13" / f"normalisation_r{k}.json"),
                                  "forecast": "anen", "fallback": "Deployed(monitor + OOD |z|>6) -> B0"}
    ep = OUT / "exploratory_plan.json"
    rec["exploratory"] = {}
    for k, p in (json.loads(ep.read_text()) if ep.exists() else {}).items():
        m = L14 / p["tag"] / p["algo"] / f"r{k}" / f"seed{p['median_seed']}" / "best_model.zip"
        rec["exploratory"][k] = {"addendum": p["tag"][1:], "policy": ALG[p["algo"]], "algo": p["algo"], "cid": p["cid"],
                                 "seed": p["median_seed"], "model": str(m.relative_to(roles.RESULTS)), "model_sha256": sha(m),
                                 "clears_band": p["clears_band"], "regime_context": False,
                                 "note": "exploratory (addendum); reported apart, never the released policy"}
    body = json.dumps(rec, sort_keys=True)
    rec["fingerprint_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    (OUT / "selection_record.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    br.verify_contract()
    OUT.mkdir(parents=True, exist_ok=True)
    {"evaluate": evaluate, "select": select, "release": release}[sys.argv[1]]()
