"""
Train one (algo, regime, seed) run, or the whole benchmark grid in parallel.

  python -m o3c.train --grid --workers 11            # DQN, PPO, SAC x 3 regimes x 5 seeds
  python -m o3c.train --algo dqn --regime 0 --seed 0

Same environment, reward, observation, transition budget and checkpoint rule for every algorithm.
Checkpoints are scored on the VALIDATE years (2020-21, 150 s, centre anchor) against B0 (constant 0.030):
accept if delivery >= 95 % of B0 and no over-limit time, then fewest shield hours; if none is accepted the
highest-reward checkpoint is kept and marked accepted=False.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from o3c import plant as P

OUT = P.ROOT / "results_o3c"
ALGOS = ("dqn", "ppo", "sac")
SEEDS = (0, 1, 2, 3, 4)
STEPS = 300_000
EVAL_EVERY = 75_000


def b0_validate(regime):
    rows = [P.run_year(regime, y, P.FLOW_NOMINAL) for y in P.VALIDATE_YEARS]
    return {k: float(np.mean([r[k] for r in rows])) for k in ("g_annual", "shield_h")}


def score(model, algo, regime):
    from o3c.env import PolicyController
    from o3c.reward import LAMBDA, normalisers
    ctl = PolicyController(model, algo == "sac")
    rows = [P.run_year(regime, y, ctl) for y in P.VALIDATE_YEARS]
    m = {k: float(np.mean([r[k] for r in rows])) for k in ("g_annual", "g_window", "shield_h", "unmet", "mean_flow")}
    m["over_limit_h"] = float(sum(r["over_limit_h"] for r in rows))
    e0 = normalisers()[str(regime)]["twin_edel_kWh_yr"] / 8760.0
    m["reward_yr"] = (m["g_annual"] - LAMBDA * m["shield_h"]) / e0
    return m


def make_model(algo, env, seed):
    from stable_baselines3 import DQN, PPO, SAC
    net = dict(net_arch=[64, 64])
    if algo == "dqn":
        return DQN("MlpPolicy", env, seed=seed, learning_rate=5e-4, buffer_size=100_000, learning_starts=5_000,
                   batch_size=128, gamma=0.995, train_freq=4, gradient_steps=1, target_update_interval=2_000,
                   exploration_fraction=0.3, exploration_final_eps=0.05, policy_kwargs=net, device="cpu")
    if algo == "ppo":
        return PPO("MlpPolicy", env, seed=seed, learning_rate=3e-4, n_steps=2016, batch_size=144, n_epochs=10,
                   gamma=0.995, gae_lambda=0.95, ent_coef=0.01, policy_kwargs=net, device="cpu")
    return SAC("MlpPolicy", env, seed=seed, learning_rate=3e-4, buffer_size=100_000, learning_starts=5_000,
               batch_size=128, gamma=0.995, train_freq=4, gradient_steps=1, ent_coef="auto", policy_kwargs=net,
               device="cpu")


def train_one(algo, regime, seed, steps=STEPS):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3.common.monitor import Monitor
    from o3c.env import FlowEnv
    rdir = OUT / "models" / f"{algo}_r{regime}_s{seed}"
    done = rdir / "result.json"
    if done.exists():
        return json.loads(done.read_text())
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env = Monitor(FlowEnv(regime, continuous=(algo == "sac"), seed=seed))
    env.reset(seed=seed)
    model = make_model(algo, env, seed)
    base = b0_validate(regime)
    history, best_key = [], None
    for k in range(steps // EVAL_EVERY):
        model.learn(EVAL_EVERY, reset_num_timesteps=(k == 0))
        m = score(model, algo, regime)
        m["steps"] = int(model.num_timesteps)
        m["delivery_vs_b0"] = m["g_annual"] / base["g_annual"]
        m["shield_cut"] = 1.0 - m["shield_h"] / base["shield_h"]
        m["accepted"] = bool(m["delivery_vs_b0"] >= 0.95 and m["over_limit_h"] == 0.0)
        history.append(m)
        key = (m["accepted"], -m["shield_h"] if m["accepted"] else m["reward_yr"])
        if best_key is None or key > best_key:
            best_key = key
            model.save(rdir / "best_model")
    model.save(rdir / "final_model")
    best = max(history, key=lambda m: (m["accepted"], -m["shield_h"] if m["accepted"] else m["reward_yr"]))
    out = {"algo": algo, "regime": regime, "seed": seed, "steps": steps, "minutes": (time.time() - t0) / 60.0,
           "b0": base, "best": best, "history": history, "dt_train_s": P.DT_SEARCH}
    done.write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--algo", choices=ALGOS)
    ap.add_argument("--regime", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    OUT.mkdir(exist_ok=True)
    if not a.grid:
        r = train_one(a.algo, a.regime, a.seed, a.steps)
        print(json.dumps({k: r[k] for k in ("algo", "regime", "seed", "minutes", "best")}, indent=1))
        return
    jobs = [(al, r, s) for s in SEEDS for al in ALGOS for r in (0, 1, 2)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(train_one, al, r, s, a.steps): (al, r, s) for al, r, s in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            al, r, s = futs[f]
            try:
                b = f.result()["best"]
                print(f"[{n}/{len(jobs)} {(time.time()-t0)/60:.1f} min] {al} r{r} s{s}: delivery {b['delivery_vs_b0']:.3f} "
                      f"shield_cut {b['shield_cut']:.3f} accepted={b['accepted']}", flush=True)
            except Exception as e:                       # noqa: BLE001 - keep the rest of the grid running
                print(f"[{n}/{len(jobs)}] FAILED {al} r{r} s{s}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
