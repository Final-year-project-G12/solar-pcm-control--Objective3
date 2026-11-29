"""
scripts/l14_train.py -- L14: one DRL training run (algorithm, regime, seed, forecast mode), as pre-registered in
results/.../l13/preregistration.json (refuses to run without it, or if its SHA-256 changed).

Training: o3c/env.UKEnv on the training years (2016-2019; --refit adds 2022-2023), 150 s, three reset states and random
initial water temperature, stochastic demand, domain randomisation. Every budget/6 steps the deterministic policy is saved
and scored on 2020-2021 at 18.75 s (fully_solid, nominal, same forecast mode). The run's checkpoint follows the
pre-registered rule (acceptance-feasible with the fewest shield hours; otherwise the highest validation reward).
Writes l14/<tag>/<algo>/r<regime>/seed<s>/: ckpt_<n>.zip, val_scores.csv, best.json, best_model.zip, train_log.csv.
Usage: python scripts/l14_train.py --algo ppo --regime 1 --seed 0 --steps 300000 [--forecast anen] [--tag main] [--refit]
       --regime all  trains strategy B (one policy for the four regimes, regime one-hot in the observation)
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import os

# numpy/MKL (conda) and torch each ship libiomp5md.dll; with one torch thread the duplicate runtime is the documented
# low-risk case. Determinism is checked in tests/test_c_drl.py (same seed -> identical training run).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                                   # noqa: E402
from o3c import roles                                          # noqa: E402
from o3c.env import L13, ContinuousActionWrapper, UKEnv, addendum_weights, load_addendum, load_prereg, reward_terms   # noqa: E402

L14 = roles.RESULTS / "l14"
DT_SEL = float(br.load_config()["time_step_s"]["select_and_test"])


def check_prereg():
    h = hashlib.sha256((L13 / "preregistration.json").read_bytes()).hexdigest()
    want = (L13 / "preregistration.sha256").read_text().split()[0]
    if h != want:
        sys.exit("preregistration.json changed after it was registered")
    return h


class MultiRegimeEnv(UKEnv):
    """Strategy B: each episode draws a regime; the observation carries a regime one-hot."""

    def __init__(self, **kw):
        self.envs = [UKEnv(k, regime_context=True, **kw) for k in range(4)]
        self.cur = self.envs[0]
        self.observation_space, self.action_space = self.cur.observation_space, self.cur.action_space
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            for i, e in enumerate(self.envs):
                e.reset(seed=seed + i)
            self._rng = np.random.default_rng(seed)
        self.cur = self.envs[int(self._rng.integers(4))]
        return self.cur.reset(options=options)

    def step(self, a):
        return self.cur.step(a)


def validation_score(algo, path, regime, forecast, ctx, b0, addendum=None):
    from o3c.episode import Episode, run
    from o3c.deploy import Deployed
    from o3c.policies import SB3Controller
    rows = []
    for y in roles.years_for("validate"):
        w = roles.load_weather(regime, y, "validate")
        ctl = Deployed(SB3Controller(algo, str(path), regime, ctx, forecast=forecast), ood_z=load_prereg()["deployment"]["ood_z"])
        ep = run(ctl, Episode(regime, w, DT_SEL, initial_pcm_state="solid", forecast=forecast))
        s = ep.summary()
        pr = load_prereg()
        wts = {**pr["weights"], **pr["per_regime"][str(regime)], **addendum_weights(addendum, regime)}
        window = set(br.load_config()["service"]["window_hours"])
        prev, R = 1, 0.0
        for r in ep.rows:
            R += reward_terms(r, prev, ep.case.has_pcm, wts, window)["reward"]
            prev = r["action"]
        s["reward"] = R
        rows.append(s)
    m = pd.DataFrame(rows).mean(numeric_only=True).to_dict()
    pr = load_prereg()["per_regime"][str(regime)]
    m["feasible"] = bool(m["hours_over_limit"] == 0 and m["n_hard_violations"] == 0
                         and m["E_del_annual_kWh"] >= 0.95 * b0["E_del_annual_kWh"]
                         and m["hyg_share_days"] >= b0["hyg_share_days"] - pr["band_hyg_share"]
                         and m["E_del_window_kWh"] >= b0["E_del_window_kWh"] - pr["band_E_del_annual_kWh"])
    return m


def b0_validation(regime):
    df = pd.read_csv(roles.RESULTS / "l11" / "baselines_validate.csv")
    d = df[(df.controller == "B0") & (df.regime == regime) & (df.reset == "fully_solid")]
    return d.mean(numeric_only=True).to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["ppo", "dqn", "sac", "rppo"])
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--forecast", default="anen")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--no-val", action="store_true", help="timing benchmark only")
    ap.add_argument("--addendum", default="", help="exploratory addendum name (l13/addendum_<name>.json): reward weight override")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    pre_h = check_prereg()
    add = a.addendum or None
    if add:
        if a.regime == "all" or int(a.regime) not in load_addendum(add)["regimes"]:
            sys.exit(f"regime {a.regime} is not in addendum {add}")
    multi = a.regime == "all"
    regimes = list(range(4)) if multi else [int(a.regime)]
    years = roles.years_for("train") + (roles.years_for("extra_train") if a.refit else [])
    out = L14 / a.tag / a.algo / (f"r{a.regime}") / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(years=years, forecast=a.forecast)
    env = MultiRegimeEnv(**kw) if multi else UKEnv(regimes[0], weights_override=addendum_weights(add, regimes[0]), **kw)
    if a.algo == "sac":
        env = ContinuousActionWrapper(env)
    from stable_baselines3.common.monitor import Monitor
    env = Monitor(env)
    pk = dict(net_arch=[64, 64])
    common = dict(gamma=0.995, seed=a.seed, verbose=0, device="cpu")
    if a.algo == "ppo":
        from stable_baselines3 import PPO
        model = PPO("MlpPolicy", env, policy_kwargs=pk, **common)
    elif a.algo == "dqn":
        from stable_baselines3 import DQN
        model = DQN("MlpPolicy", env, policy_kwargs=pk, learning_starts=10000, exploration_fraction=0.2, **common)
    elif a.algo == "sac":
        from stable_baselines3 import SAC
        model = SAC("MlpPolicy", env, policy_kwargs=pk, **common)
    else:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO("MlpLstmPolicy", env, policy_kwargs={"lstm_hidden_size": 64, "net_arch": [64, 64]}, **common)
    every = a.steps // 6
    rows = []
    t0 = time.time()
    b0 = {k: b0_validation(k) for k in regimes} if not a.no_val else {}
    for i in range(1, 7):
        model.learn(total_timesteps=every, reset_num_timesteps=(i == 1))
        p = out / f"ckpt_{i * every}.zip"
        model.save(p)
        rec = {"steps": i * every, "ckpt": p.name, "train_wall_s": round(time.time() - t0, 1)}
        if not a.no_val:
            for k in regimes:
                s = validation_score(a.algo, p, k, a.forecast, multi, b0[k], add)
                rec.update({(f"r{k}_{m}" if multi else m): v for m, v in s.items()})
            if multi:
                rec["feasible"] = all(rec[f"r{k}_feasible"] for k in regimes)
                rec["shield_h"] = float(np.mean([rec[f"r{k}_shield_h"] for k in regimes]))
                rec["reward"] = float(np.sum([rec[f"r{k}_reward"] for k in regimes]))
        rec["wall_s"] = round(time.time() - t0, 1)
        rows.append(rec)
        pd.DataFrame(rows).to_csv(out / "val_scores.csv", index=False)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()
                          if k in ("steps", "E_del_annual_kWh", "shield_h", "hyg_share_days", "feasible", "reward", "wall_s")}),
              flush=True)
    if a.no_val:
        (out / "best.json").write_text(json.dumps({"benchmark": True, "steps": a.steps, "wall_s": rows[-1]["wall_s"]}))
        return
    v = pd.DataFrame(rows)
    feas = v[v.feasible.astype(bool)]
    pick = (feas.sort_values(["shield_h", "reward"], ascending=[True, False]).iloc[0] if len(feas)
            else v.sort_values("reward", ascending=False).iloc[0])
    shutil.copyfile(out / pick.ckpt, out / "best_model.zip")
    best = {"algo": a.algo, "regime": a.regime, "seed": a.seed, "steps": a.steps, "forecast": a.forecast, "tag": a.tag,
            "refit": a.refit, "years": years, "checkpoint": pick.ckpt, "feasible": bool(pick.feasible),
            "rule": "acceptance-feasible with the fewest shield hours, else the highest validation reward",
            "preregistration_sha256": pre_h, "addendum": add, "o3_config_sha256": br.config_hash(), "contract_sha256": br.CONTRACT_SHA256,
            "val": {k: (float(pick[k]) if isinstance(pick[k], (int, float, np.floating, np.integer)) else str(pick[k]))
                    for k in pick.index}}
    (out / "best.json").write_text(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
