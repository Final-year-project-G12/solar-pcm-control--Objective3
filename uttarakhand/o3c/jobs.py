"""
o3c/jobs.py
===========
One evaluation job = (controller spec, regime, year, role, time step, episode options) -> one summary row. Top-level so that
ProcessPoolExecutor can pickle it (Windows spawn). Every row carries the O3 config hash, the contract hash and the plant hash.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

RESET = {"fully_solid": "solid", "partially_charged": "mid", "fully_liquid": "liquid"}


def stamp() -> dict:
    from o3c import bridge as br
    return {"o3_config_sha256": br.config_hash()[:16], "contract_sha256": br.CONTRACT_SHA256[:16],
            "plant_hash": br.load_config()["plant_hash"]}


def _init_worker():
    # torch is imported only by the jobs that need it (SB3 policies set their own thread count): importing it in every worker
    # cost ~0.5 GB each and exhausted the page file with 16 workers
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # numpy/MKL and torch both ship libiomp5md.dll


def make_controller(spec: dict):
    from o3c import controllers as C
    kind = spec["kind"]
    if kind == "fixed":
        return C.FixedActions(np.load(spec["actions_npy"])[spec.get("row", 0)] if spec.get("row") is not None
                              else np.load(spec["actions_npy"]), spec.get("name", "fixed"))
    if kind == "sb3":
        from o3c.policies import SB3Controller
        return SB3Controller(**spec["args"])
    return C.make(kind, spec.get("params"), spec.get("seed", 0))


def load_weather(regime, year, role, point=None, lock_fingerprint=None):
    from o3c import roles
    if role == "report" and lock_fingerprint:
        roles.attach_existing_lock(lock_fingerprint)
    return roles.load_weather(regime, year, role, point=point)


def run_job(job: dict) -> dict:
    from o3c.episode import Episode, run
    t0 = time.time()
    if job.get("role") == "test":
        from o3c import roles
        roles.join_o3_test_lock(job["run_id"])
    w = load_weather(job["regime"], job["year"], job["role"], job.get("point"), job.get("lock_fingerprint"))
    ep_kw = dict(job.get("episode", {}))
    ep = Episode(job["regime"], w, job["dt_s"], **ep_kw)
    ctl = make_controller(job["controller"])
    run(ctl, ep)
    s = ep.summary()
    row = {k: v for k, v in job.items() if k not in ("controller", "episode")}
    row.update({"controller": job["controller"].get("name", job["controller"]["kind"]),
                "params": str(job["controller"].get("params", "")),
                **{f"ep_{k}": v for k, v in ep_kw.items() if not isinstance(v, (list, np.ndarray))},
                **s, **stamp(), "wall_s": round(time.time() - t0, 1)})
    if job.get("save_actions"):
        row["actions"] = np.array([r["action"] for r in ep.rows], dtype=np.int8)
    return row


def run_many(jobs: list[dict], workers: int = 8, fn=run_job, progress: bool = True) -> list[dict]:
    rows = []
    if workers <= 1:
        for j in jobs:
            rows.append(fn(j))
        return rows
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for i, r in enumerate(ex.map(fn, jobs, chunksize=1)):
            rows.append(r)
            if progress and (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    return rows
