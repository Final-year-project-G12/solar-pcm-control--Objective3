"""
scripts/l11_oracle_mpc.py -- L11 steps 2-3: near-oracle (both objectives) and B3 MPC on the validation years 2020-2021.

  oracle  o3c/oracle.near_oracle per regime, year, reset state and objective (search at 150 s, perfect weather and demand);
          the actions are saved (oracle_actions.npz) and replayed at 18.75 s with the 50 C twin -> oracle_validate.csv
  mpc     B3 MPC (150 s model, smart-persistence GHI forecast, 24 h persistence ambient) on the 18.75 s plant
          -> mpc_validate.csv
Usage: python scripts/l11_oracle_mpc.py oracle|mpc [--workers 8]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import bridge as br                         # noqa: E402
from o3c import roles                                # noqa: E402
from o3c.jobs import RESET, run_many, stamp          # noqa: E402

OUT = roles.RESULTS / "l11"
YEARS = roles.years_for("validate")
DT = float(br.load_config()["time_step_s"]["select_and_test"])


def oracle_job(j):
    import time
    from o3c.controllers import FixedActions
    from o3c.episode import Episode, run
    from o3c.oracle import near_oracle
    t0 = time.time()
    w = roles.load_weather(j["regime"], j["year"], "validate")
    acts = near_oracle(j["regime"], w, j["objective"], initial_pcm_state=RESET[j["reset"]])
    ep = run(FixedActions(acts), Episode(j["regime"], w, DT, initial_pcm_state=RESET[j["reset"]], secondary=True))
    return {**j, "controller": f"oracle_{j['objective']}", "dt_s": DT, **ep.summary(), **stamp(),
            "wall_s": round(time.time() - t0, 1), "actions": acts.astype(np.int8)}


def oracle(workers):
    jobs = [{"regime": k, "year": y, "role": "validate", "reset": r, "objective": o}
            for o in ("shield", "del") for k in range(4) for y in YEARS for r in RESET]
    rows = run_many(jobs, workers, fn=oracle_job)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "oracle_actions.npz",
                        **{f"{r['controller']}_r{r['regime']}_{r['year']}_{r['reset']}": r.pop("actions") for r in rows})
    pd.DataFrame(rows).to_csv(OUT / "oracle_validate.csv", index=False)


def mpc(workers):
    jobs = [{"regime": k, "year": y, "role": "validate", "dt_s": DT, "reset": r, "controller": {"kind": "B3", "name": "B3"},
             "episode": {"initial_pcm_state": RESET[r], "secondary": True, "forecast": "smart"}}
            for k in range(4) for y in YEARS for r in RESET]
    rows = run_many(jobs, workers)
    pd.DataFrame(rows).to_csv(OUT / "mpc_validate.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["oracle", "mpc"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    br.verify_contract()
    {"oracle": oracle, "mpc": mpc}[a.stage](a.workers)
