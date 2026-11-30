"""
scripts/l13_prereg.py -- L13: scenario statistics, normalisation and the PRE-REGISTRATION file (before any DRL training).

  stats   B0 on every TRAINING year (2016-2019), 150 s, nominal, AnEn forecast, per regime: observation mean / std
          (l13/normalisation_r<k>.json), B0 mean hourly 45 C delivery E_n and annual shield hours S0 (the reward's scale and
          the break-even exchange rate). Only train-role years are read.
  prereg  writes l13/preregistration.json (reward weights, per-regime E_n / lam, acceptance rule R12, hygiene guardrail with
          the frozen O3 band, seeds, budget rule, algorithms and hyper-parameters, checkpoint-selection rule, forecast mode,
          domain randomisation) and its SHA-256 (preregistration.sha256). Refuses to overwrite an existing file.
Usage: python scripts/l13_prereg.py stats|prereg|stats_modes
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                       # noqa: E402
from o3c import roles                              # noqa: E402
from o3c.env import L13, OBS, ObsBuilder           # noqa: E402

PRE = L13 / "preregistration.json"


def stats_one(k, mode="anen"):
    from o3c.controllers import B0AlwaysOn
    from o3c.episode import Episode
    X, E, S = [], [], []
    for y in roles.years_for("train"):
        w = roles.load_weather(k, y, "train")
        ep = Episode(k, w, br.load_config()["time_step_s"]["train"], forecast=mode, initial_pcm_state="solid")
        ob = ObsBuilder(ep, np.random.default_rng(0))
        c = B0AlwaysOn()
        while not ep.done:
            X.append(ob.vector())
            rec = ep.step(c.act(ep))
            ob.update_hygiene(rec)
        s = ep.summary()
        E.append(s["E_del_annual_kWh"])
        S.append(s["shield_h"])
    X = np.array(X)
    sd = X.std(axis=0)
    sd[sd < 1e-6] = 1.0
    # prev_action is constant under B0: scale it as a 0/1 flag
    i = OBS.index("prev_action")
    mu = X.mean(axis=0)
    mu[i], sd[i] = 0.5, 0.5
    L13.mkdir(parents=True, exist_ok=True)
    f = L13 / (f"normalisation_r{k}.json" if mode == "anen" else f"normalisation_r{k}_{mode}.json")
    if mode != "anen" and f.exists():
        sys.exit(f"{f} exists")
    f.write_text(json.dumps({"fields": OBS, "mean": mu.tolist(), "std": sd.tolist(),
                             "source": f"B0, train years 2016-2019, 150 s, forecast {mode}"}, indent=1))
    return {"regime": k, "E_del_annual_kWh_mean": float(np.mean(E)), "E_n_Wh": float(np.mean(E)) * 1000 / 8760,
            "S0_shield_h_mean": float(np.mean(S)), "years": roles.years_for("train")}


def stats():
    rows = [stats_one(k) for k in range(4)]          # one process: the page file allows only ~8 python processes at once
    pd.DataFrame(rows).to_csv(L13 / "b0_train_stats.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def stats_modes():
    """Scalers for the forecast-value runs (none / smart / perfect); the registered AnEn scaler is not touched."""
    for mode in ("none", "smart", "perfect"):
        for k in range(4):
            stats_one(k, mode)


def prereg():
    if PRE.exists():
        sys.exit(f"{PRE} exists: the pre-registration is frozen (delete only with a logged reason)")
    st = pd.read_csv(L13 / "b0_train_stats.csv").set_index("regime")
    band = pd.read_csv(roles.RESULTS / "l11" / "o3_band.csv")
    hyg_band = {int(r.regime): float(r.band) for r in band[band.metric == "hyg_share_days"].itertuples()}
    del_band = {int(r.regime): float(r.band) for r in band[band.metric == "E_del_annual_kWh"].itertuples()}
    sh_band = {int(r.regime): float(r.band) for r in band[band.metric == "shield_h"].itertuples()}
    per = {}
    for k in range(4):
        S0 = float(st.loc[k, "S0_shield_h_mean"])
        lam = 0.05 * 8760.0 / max(S0, 1.0)
        per[str(k)] = {"E_norm_Wh": float(st.loc[k, "E_n_Wh"]), "S0_shield_h": S0, "lam": lam,
                       "band_hyg_share": hyg_band[k], "band_E_del_annual_kWh": del_band[k], "band_shield_h": sh_band[k]}
    cfg = br.load_config()
    pr = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "plant_hash": cfg["plant_hash"],
        "o3_config_sha256": br.config_hash(), "contract_sha256": br.CONTRACT_SHA256,
        "reward_form": "w_d E_del/E_n - w_u E_unmet/E_n + w_r E_del,window/E_n - w_c switch - w_b unneeded_bypass - lam shield_h",
        "weights": {"w_d": 1.0, "w_u": 0.5, "w_r": 0.5, "w_c": 0.05, "w_b": 0.1,
                    "unneeded_top_below_C": 62.0, "unneeded_pcm_below_C": 56.0},
        "weights_rationale": {
            "w_d": "unit: one hour of B0's mean 45 C delivery (E_n) = 1",
            "w_u": "unmet demand at half the delivery weight: delivery and unmet are nearly complementary at fixed demand, so a "
                   "full weight would double-count the same energy",
            "w_r": "evening-window delivery (18:00-09:00) counted 1.5x in total: O2's PCM gain is an evening-window gain",
            "w_c": "a pump switch costs 0.05 E_n (wear; a controller chattering every hour of daylight loses ~5 % of its delivery reward)",
            "w_b": "bypassing while the store is well below both guards (T_top < 62 C, T_pcm < 56 C) costs 0.1 E_n per hour",
            "lam": "break-even exchange rate: cutting ALL of B0's training-year shield hours is worth exactly the R12 margin "
                   "(5 % of annual delivery, 0.05 x 8760 E_n); a policy that cuts shield hours more cheaply than that gains reward",
        },
        "per_regime": per,
        "acceptance_R12": "zero hard-limit hours (kernel over-limit seconds and hard violations) in every regime and year; annual 45 C "
                          "delivery >= 95 % of B0 in EVERY regime; hygiene share >= B0 - band_hyg_share and evening-window "
                          "delivery >= B0 - band_E_del_annual_kWh; then the largest shield-hour cut whose paired day-block "
                          "bootstrap interval (7-day blocks) clears band_shield_h wins. If none clears it, B0 stays the policy.",
        "hygiene_guardrail_D6": "as in acceptance; regime 3 is also reported with the scheduled hygiene cycle (no bypass on the first "
                                "day with forecast sun after 3 days without 60 C)",
        "deployment": {"ood_z": 6.0,
                       "rule": "every evaluation of a learned policy (checkpoint scoring, selection, test, stress) runs it as deployed: "
                               "the sensor monitor first (fault -> B0 action, logged), then an out-of-distribution guard (any "
                               "standardised observation field beyond |z| > 6 of the training-year B0 statistics -> B0 action); the "
                               "kernel shield stays the only actuator override"},
        "seeds": cfg["seeds"],
        "algorithms": {"PPO": "SB3 PPO, MlpPolicy [64, 64], SB3 defaults, gamma 0.995",
                       "DQN": "SB3 DQN (Double DQN target, SB3 defaults), MlpPolicy [64, 64], gamma 0.995, learning_starts 10000, "
                              "exploration_fraction 0.2",
                       "SAC": "SB3 SAC on the 1-D continuous action binned at 0 (the discrete-action variant the plan allows, as "
                              "Tamil Nadu), MlpPolicy [64, 64], gamma 0.995, SB3 defaults",
                       "RecurrentPPO": "sb3-contrib RecurrentPPO, MlpLstmPolicy (LSTM 64), gamma 0.995, SB3 defaults"},
        "budget_rule": "the same number of environment steps for every algorithm; 600k by default; if the L14 timing benchmark "
                       "projects stage 1 (2 regimes x 4 algorithms x 5 seeds) above 10 h wall time on this machine, 300k for all; "
                       "the hyper-parameter search is cut before seeds (D7)",
        "checkpoints": "6 evenly spaced checkpoints per run, each scored on 2020-2021 at 18.75 s (fully_solid, nominal, AnEn); the run's "
                       "checkpoint = the acceptance-feasible one with the fewest shield hours; if none is feasible, the one with the "
                       "highest validation reward",
        "selection_L15": "per regime and candidate (algorithm x sharing strategy): every seed's chosen checkpoint is evaluated as "
                         "deployed on 2020-2021 at 18.75 s (fully_solid, nominal) with daily records; a seed is ACCEPTED if it meets "
                         "acceptance_R12 except the band test; a candidate is eligible if >= 3 of 5 seeds are accepted; its score is "
                         "the median shield-hour cut (B0 - seed) over accepted seeds; the median seed's 7-day-block paired bootstrap "
                         "(2000 resamples) 95 % lower bound of the cut must exceed band_shield_h; the eligible candidate with the "
                         "largest score wins; if none, B0 stays the policy. Rule baselines B1-B3 are reported beside it, never "
                         "selected. Final refit: the winner retrained with 2022-2023 added (same algorithm, budget, seeds); the "
                         "released model = the feasible refit seed with the fewest validation shield hours, else the original "
                         "median seed.",
        "stages": "stage 1: regimes 1 and 3, all algorithms; stage 2: regimes 0 and 2 for every algorithm not clearly worse (median "
                  "validation shield cut below B1's AND failing the 95 % delivery rule in stage 1 = clearly worse)",
        "forecast_mode_training": "anen (leave-one-year-out archive)",
        "forecast_value_report": "best algorithm per regime retrained with none / smart / anen / perfect (perfect = upper bound only)",
        "sharing": "A: specialist per regime; B: one Uttarakhand policy with a regime one-hot context",
        "domain_randomisation": cfg["domain_randomisation"], "stochastic_demand": cfg["demand"]["stochastic"],
        "training_years": roles.years_for("train"), "validation_years": roles.years_for("validate"),
        "final_refit_years": roles.years_for("train") + roles.years_for("extra_train"),
        "time_steps_s": cfg["time_step_s"],
    }
    PRE.write_text(json.dumps(pr, indent=1))
    h = hashlib.sha256(PRE.read_bytes()).hexdigest()
    (L13 / "preregistration.sha256").write_text(h + "  preregistration.json\n")
    print("pre-registered", h)
    print(json.dumps(per, indent=1))


if __name__ == "__main__":
    br.verify_contract()
    {"stats": stats, "prereg": prereg, "stats_modes": stats_modes}[sys.argv[1]]()
