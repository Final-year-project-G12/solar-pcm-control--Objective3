"""
Selection -> confirmation -> pre-registration -> ONE final-year evaluation.

  python -m o3c.evaluate select      # benchmark table over all seeds + 37.5 s / 3-anchor check on 2020-21
  python -m o3c.evaluate prereg      # freeze controllers, hashes and rules (unlocks 2022-23)
  python -m o3c.evaluate final       # 2022-23, once (refuses a second run)
  python -m o3c.evaluate faults      # observation-fault stress test of the selected policy (2020-21)
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from o3c import plant as P
from o3c.controllers import Rule

OUT = P.ROOT / "results_o3c"
WORKERS = 5
ALGOS = ("dqn", "ppo", "sac")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _model(path, algo):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import DQN, PPO, SAC
    return {"dqn": DQN, "ppo": PPO, "sac": SAC}[algo].load(path, device="cpu")


def controller(spec: dict, regime: int):
    if spec["kind"] == "b0":
        return P.FLOW_NOMINAL
    if spec["kind"] == "b1":
        b = json.loads((OUT / "b1_selected.json").read_text())[str(regime)]
        return Rule(mode="guard", low=b["base"], high=0.010, t_thr=b["thr"])
    from o3c.env import PolicyController
    return PolicyController(_model(str(OUT / spec["path"]), spec["algo"]), spec["algo"] == "sac")


def _one(job):
    regime, year, anchor, name, spec = job
    r = P.run_year(regime, year, controller(spec, regime), anchor=anchor, dt=P.DT_CONFIRM)
    return {"regime": regime, "year": year, "anchor": anchor, "controller": name, **r}


def benchmark() -> pd.DataFrame:
    rows = []
    for f in sorted((OUT / "models").glob("*/result.json")):
        d = json.loads(f.read_text())
        b = d["best"]
        rows.append({"algo": d["algo"], "regime": d["regime"], "seed": d["seed"], "minutes": d["minutes"],
                     "path": f"models/{f.parent.name}/best_model.zip",
                     **{k: b[k] for k in ("delivery_vs_b0", "shield_cut", "accepted", "reward_yr", "mean_flow", "steps")}})
    return pd.DataFrame(rows)


def picks(df: pd.DataFrame) -> dict:
    """Best seed per (algo, regime): accepted first, then largest shield cut; else largest reward."""
    out = {}
    for (algo, regime), g in df.groupby(["algo", "regime"]):
        ok = g[g.accepted]
        row = ok.sort_values("shield_cut").iloc[-1] if len(ok) else g.sort_values("reward_yr").iloc[-1]
        out[f"{algo}_r{regime}"] = {"kind": "rl", "algo": algo, "path": row["path"], "seed": int(row.seed)}
    return out


def choose_algorithm(df: pd.DataFrame) -> str:
    """Pre-declared: most accepted runs across all regimes and seeds, then largest mean shield cut over ALL runs
    (rejected runs count as zero cut, so collapsed seeds cannot be hidden)."""
    s = df.assign(eff=np.where(df.accepted, df.shield_cut, 0.0)).groupby("algo").agg(acc=("accepted", "mean"),
                                                                                    eff=("eff", "mean"))
    return s.sort_values(["acc", "eff"]).index[-1]


def run_matrix(years, specs_by_regime) -> pd.DataFrame:
    jobs = [(r, y, a, name, spec) for r in (0, 1, 2) for y in years for a in P.ANCHORS
            for name, spec in specs_by_regime[r].items()]
    with ProcessPoolExecutor(WORKERS) as ex:
        return pd.DataFrame(list(ex.map(_one, jobs)))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    m = df.groupby(["regime", "controller"]).agg(delivered_kWh=("g_annual", "mean"), window_kWh=("g_window", "mean"),
                                                  shield_h=("shield_h", "mean"), unmet_kWh=("unmet", "mean"),
                                                  over_limit_h=("over_limit_h", "sum"),
                                                  t_water_max=("t_water_max", "max"), t_pcm_max=("t_pcm_max", "max"),
                                                  mean_flow=("mean_flow", "mean")).reset_index()
    b0 = m[m.controller == "B0"].set_index("regime")
    m["delivery_vs_B0"] = m.delivered_kWh / m.regime.map(b0.delivered_kWh)
    m["shield_cut_vs_B0"] = 1 - m.shield_h / m.regime.map(b0.shield_h)
    m["meets_95pct_no_overlimit"] = (m.delivery_vs_B0 >= 0.95) & (m.over_limit_h == 0)
    b1 = m[m.controller == "B1"].set_index("regime")
    m["beats_B1"] = ((m.delivered_kWh >= m.regime.map(b1.delivered_kWh)) & (m.shield_h <= m.regime.map(b1.shield_h))
                     & (m.controller != "B1"))
    return m


def specs(sel: dict) -> dict:
    return {r: {"B0": {"kind": "b0"}, "B1": {"kind": "b1"}, **{a.upper(): sel[f"{a}_r{r}"] for a in ALGOS}}
            for r in (0, 1, 2)}


def cmd_select():
    df = benchmark()
    df.to_csv(OUT / "benchmark_all_runs.csv", index=False)
    g = df.groupby(["algo", "regime"]).agg(seeds=("seed", "count"), accepted=("accepted", "sum"),
                                           delivery_mean=("delivery_vs_b0", "mean"), delivery_sd=("delivery_vs_b0", "std"),
                                           cut_mean=("shield_cut", "mean"), cut_sd=("shield_cut", "std"),
                                           minutes=("minutes", "mean")).reset_index()
    t95 = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776}
    g["cut_ci95"] = [t95.get(n, np.nan) * s / np.sqrt(n) for n, s in zip(g.seeds, g.cut_sd)]
    g.to_csv(OUT / "benchmark_summary.csv", index=False)
    sel = picks(df)
    chosen = choose_algorithm(df)
    (OUT / "selection.json").write_text(json.dumps({"chosen_algorithm": chosen, "picks": sel}, indent=1))
    print(g.round(3).to_string(index=False))
    print("chosen algorithm:", chosen)
    raw = run_matrix(P.VALIDATE_YEARS, specs(sel))
    raw.to_csv(OUT / "validate_confirm_raw.csv", index=False)
    s = summarise(raw)
    s.to_csv(OUT / "validate_confirm_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


def cmd_prereg():
    if P.PREREG.exists():
        raise SystemExit("pre-registration already written")
    sel = json.loads((OUT / "selection.json").read_text())
    rec = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "final_years": list(P.FINAL_YEARS),
           "fidelity": {"dt_s": P.DT_CONFIRM, "anchors": list(P.ANCHORS), "control_step_h": 1},
           "primary_controller": sel["chosen_algorithm"].upper(),
           "secondary": ["B0", "B1"] + [a.upper() for a in ALGOS if a != sel["chosen_algorithm"]],
           "picks": sel["picks"],
           "model_sha256": {k: sha(OUT / v["path"]) for k, v in sel["picks"].items()},
           "code_sha256": {f: sha(P.ROOT / "o3c" / f) for f in ("plant.py", "env.py", "reward.py", "controllers.py", "evaluate.py")},
           "b1": json.loads((OUT / "b1_selected.json").read_text()),
           "contract_sha256": sha(P.CONTRACT_PATH),
           "rules": ["acceptance per regime: delivery (annual E_del45) >= 95 % of B0 and zero over-limit hours",
                     "among accepted: more shield-hour reduction vs B0 is better",
                     "'beats B1' requires BOTH delivery >= B1 and shield hours <= B1 (a trade-off is reported as a trade-off)",
                     "final years are run once; no controller, weight or threshold changes afterwards"],
           "disclosure": "2020-21 chose the O2 design and the controllers. 2022-25 were run by O2 as report-only "
                         "constant-flow evaluations, so 2022-23 are not unseen weather for the project. The learned "
                         "policies observe the irradiance of the hour being controlled (mildly optimistic; the "
                         "ghi_lag_1h stress case on 2020-21 measures the effect). B1 does not use irradiance."}
    P.PREREG.write_text(json.dumps(rec, indent=1))
    print("pre-registration written; primary =", rec["primary_controller"])


def cmd_final():
    lock = OUT / "final_years.lock"
    rec = json.loads(P.PREREG.read_text())
    for k, h in rec["model_sha256"].items():
        assert sha(OUT / rec["picks"][k]["path"]) == h, f"model {k} changed after pre-registration"
    for f, h in rec["code_sha256"].items():
        assert sha(P.ROOT / "o3c" / f) == h, f"{f} changed after pre-registration"
    with open(lock, "x") as fh:                      # exclusive: a second run fails
        fh.write(rec["written_utc"])
    raw = run_matrix(P.FINAL_YEARS, specs(rec["picks"]))
    raw.to_csv(OUT / "final_raw.csv", index=False)
    s = summarise(raw)
    s.to_csv(OUT / "final_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


class Faulty:
    """Corrupts what the controller SEES; the plant (and its shield) keep the true state."""

    def __init__(self, inner, fault):
        self.inner, self.fault = inner, fault

    def reset(self):
        self.inner.reset()
        self.rng = np.random.default_rng(7)
        self.kc = 1.0

    def act(self, st, last):
        obs = self.inner.obs
        real = obs.__class__.__call__

        def corrupted(st_, last_):
            o = real(obs, st_, last_)
            if self.fault == "ghi_dead":
                o[[0, 12, 13, 14, 15]] = 0.0
            elif self.fault == "tank_bias_+2C":
                o[2] += 2.0 / 25.0
                o[3] += 2.0 / 25.0
                o[6] -= 2.0 / 20.0
            elif self.fault == "sensor_noise":
                o[[0, 2, 3]] += self.rng.normal(0.0, 0.05, 3).astype(np.float32)
            elif self.fault == "ghi_lag_1h":
                y, i = st_.y, st_.i
                p = max(i - 1, 0)
                if y["clear"][p] > 20.0:
                    self.kc = float(np.clip(y["ghi"][p] / y["clear"][p], 0.0, 1.2))
                o[0] = y["ghi"][p] / 1000.0
                o[12:15] = [self.kc * y["clear"][min(i + k, st_.n - 1)] / 1000.0 for k in (1, 2, 3)]
                o[15] = self.kc
            elif self.fault == "pcm_estimate_lost":
                o[[4, 5]] = 0.0
            return o

        self.inner.obs = _Obs(obs, corrupted)
        flow = self.inner.act(st, last)
        self.inner.obs = obs
        obs.prev_flow = flow
        return flow


class _Obs:
    def __init__(self, base, fn):
        self.base, self.fn = base, fn

    def __call__(self, st, last):
        return self.fn(st, last)

    def __setattr__(self, k, v):
        object.__setattr__(self, k, v)


FAULTS = ("nominal", "ghi_dead", "tank_bias_+2C", "sensor_noise", "pcm_estimate_lost", "ghi_lag_1h")


def _fault(job):
    regime, year, fault, spec = job
    r = P.run_year(regime, year, Faulty(controller(spec, regime), fault))
    return {"regime": regime, "year": year, "fault": fault, **r}


def cmd_faults():
    sel = json.loads((OUT / "selection.json").read_text())
    a = sel["chosen_algorithm"]
    jobs = [(r, y, f, sel["picks"][f"{a}_r{r}"]) for r in (0, 1, 2) for y in P.VALIDATE_YEARS for f in FAULTS]
    with ProcessPoolExecutor(WORKERS) as ex:
        df = pd.DataFrame(list(ex.map(_fault, jobs)))
    g = df.groupby(["regime", "fault"])[["g_annual", "shield_h", "over_limit_h"]].mean().reset_index()
    g.to_csv(OUT / "fault_stress.csv", index=False)
    print(g.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "prereg", "final", "faults"))
    {"select": cmd_select, "prereg": cmd_prereg, "final": cmd_final, "faults": cmd_faults}[ap.parse_args().cmd]()
