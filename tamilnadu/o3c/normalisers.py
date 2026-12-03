"""Water-only twin (0.030 kg/s) of each regime over the TRAIN years: the reward normalisers. python -m o3c.normalisers"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from o3c import plant as P


def _one(job):
    r, y, water = job
    return r, y, water, P.run_year(r, y, P.FLOW_NOMINAL, water_only=water)


def main():
    out = P.ROOT / "results_o3c"
    out.mkdir(exist_ok=True)
    jobs = [(r, y, w) for r in (0, 1, 2) for y in P.TRAIN_YEARS for w in (True, False)]
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(_one, jobs))
    norm = {}
    for r in (0, 1, 2):
        tw = [m for rr, _, w, m in res if rr == r and w]
        pc = [m for rr, _, w, m in res if rr == r and not w]
        norm[str(r)] = {"twin_edel_kWh_yr": float(np.mean([m["g_annual"] for m in tw])),
                        "twin_shield_h_yr": float(np.mean([m["shield_h"] for m in tw])),
                        "pcm_B0_edel_kWh_yr": float(np.mean([m["g_annual"] for m in pc])),
                        "pcm_B0_shield_h_yr": float(np.mean([m["shield_h"] for m in pc]))}
    (out / "reward_normalisers.json").write_text(json.dumps(norm, indent=1))
    print(json.dumps(norm, indent=1))


if __name__ == "__main__":
    main()
