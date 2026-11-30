"""
scripts/l13_addendum.py -- exploratory addendum A1 to the L13 pre-registration (registered 2026-11-29, after L14 stage 1, before
any A1 training). The original preregistration.json is NOT changed and the confirmatory path (L14 -> L15 -> L16) runs on it.

Why: in stage 1 every algorithm learned (close to) B0, and under the registered reward B0 has the highest return in every PCM
regime (l14/stage1_reward_check.csv): delivery enters three times (r_del, r_unmet, r_window) while lam was set against a single
5 % delivery margin, so a shield cut is worth less than its delivery cost. A1 asks: with a shield weight large enough that a
B1-like trade-off pays, does DRL beat the rule baselines?

lam_A1 (per PCM regime) = 2 x the break-even rate at which B1 (selected parameters) and B0 earn the same registered return on the
TRAINING years 2016-2019 (150 s, fully_solid, nominal, AnEn). Only the lam weight changes; every other weight, the acceptance rule,
the checkpoint rule, the selection rule, the deployment wrapper, seeds and budget are those of the pre-registration.
Usage: python scripts/l13_addendum.py
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                       # noqa: E402
from o3c import roles                              # noqa: E402
from o3c.controllers import make                   # noqa: E402
from o3c.env import L13, load_prereg, reward_terms  # noqa: E402
from o3c.episode import Episode, run               # noqa: E402

NAME = "A1"
OUT = L13 / f"addendum_{NAME}.json"
REGIMES = [0, 1, 2]


def returns(k, name, params):
    pr = load_prereg()
    wts = {**pr["weights"], **pr["per_regime"][str(k)]}
    window = set(br.load_config()["service"]["window_hours"])
    rows = []
    for y in roles.years_for("train"):
        ep = run(make(name, params), Episode(k, roles.load_weather(k, y, "train"), br.load_config()["time_step_s"]["train"],
                                             initial_pcm_state="solid", forecast="anen"))
        T, prev = {}, 1
        for r in ep.rows:
            for a, b in reward_terms(r, prev, ep.case.has_pcm, wts, window).items():
                T[a] = T.get(a, 0.0) + b
            prev = r["action"]
        s = ep.summary()
        rows.append({"regime": k, "controller": name, "year": y, **T, "shield_h": s["shield_h"],
                     "E_del_annual_kWh": s["E_del_annual_kWh"]})
    return rows


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists: the addendum is frozen")
    br.verify_contract()
    pr = load_prereg()
    b1 = json.loads((roles.RESULTS / "l11" / "b1_selected.json").read_text())
    rows = []
    for k in REGIMES:
        rows += returns(k, "B0", None) + returns(k, "B1", b1[str(k)]["params"])
    d = pd.DataFrame(rows)
    d.to_csv(L13 / f"addendum_{NAME}_breakeven_train.csv", index=False)
    m = d.groupby(["regime", "controller"]).mean(numeric_only=True)
    per = {}
    for k in REGIMES:
        b0, bb = m.loc[(k, "B0")], m.loc[(k, "B1")]
        non0, non1 = b0.reward - b0.r_shield, bb.reward - bb.r_shield
        dsh = b0.shield_h - bb.shield_h
        be = (non0 - non1) / dsh
        per[str(k)] = {"lam_registered": pr["per_regime"][str(k)]["lam"], "lam_breakeven_B1_train": float(be),
                       "weights_override": {"lam": float(2.0 * be)},
                       "train_B0_shield_h": float(b0.shield_h), "train_B1_shield_h": float(bb.shield_h),
                       "train_nonshield_return_gap_B0_minus_B1": float(non0 - non1)}
    ad = {
        "name": NAME, "kind": "EXPLORATORY addendum (not confirmatory)", "created_utc": datetime.now(timezone.utc).isoformat(),
        "registered_after": "L14 stage 1 (regimes 1, 3) finished; stage 2 running; before any A1 training, before L15 and L16",
        "preregistration_sha256": (L13 / "preregistration.sha256").read_text().split()[0],
        "regimes": REGIMES,
        "regime_3_excluded": "water-only, B0 has 6.5 shield h/yr, below its 17.7 h band (H2: no DRL headroom)",
        "change": "lam only: lam_A1 = 2 x the training-year break-even rate against B1 (selected parameters); all other weights, "
                  "acceptance R12, checkpoint rule, selection rule, deployment, seeds 0-4, budget 300k and AnEn training as registered",
        "lam_rationale": "at 2 x break-even a B1-like trade-off earns clearly more than B0, so a learner that finds it is rewarded, "
                         "while delivery still costs ~half of what a shield hour earns at B1's rate",
        "per_regime": per,
        "algorithm_rule": "ONE algorithm: the one with the largest median validation shield cut (B0 - run, chosen checkpoint) over its "
                          "main-tag runs in regimes 0, 1 and 2 (stages 1-2); ties -> PPO",
        "selection_rule": "as selection_L15 (>= 3 of 5 seeds accepted, median cut, median-seed 7-day block bootstrap 95 % lower bound > "
                          "band_shield_h), run on 2020-2021; no refit",
        "test_rule": "the A1 policy (median accepted seed) is evaluated inside the SAME one-shot L16 test run as every other "
                     "controller and reported in a separate, labelled column; it never replaces the confirmatory L15 decision",
        "breakeven_source": f"l13/addendum_{NAME}_breakeven_train.csv",
    }
    OUT.write_text(json.dumps(ad, indent=1))
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (L13 / f"addendum_{NAME}.sha256").write_text(h + f"  addendum_{NAME}.json\n")
    print("registered", h)
    print(json.dumps(per, indent=1))


if __name__ == "__main__":
    main()
