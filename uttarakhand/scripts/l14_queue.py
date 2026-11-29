"""
scripts/l14_queue.py -- run many scripts/l14_train.py jobs, at most --parallel at a time (memory-bound on this laptop: each
training process commits ~1 GB), each in its own process with its own log. A finished run (best.json present) is skipped, so
the queue can be restarted after an interruption without retraining anything.

Usage:
  python scripts/l14_queue.py benchmark                     # timing benchmark: 50,000 steps per algorithm (regime 1, seed 0)
  python scripts/l14_queue.py stage1 --steps N              # regimes 1, 3 x {ppo, dqn, sac, rppo} x seeds 0-4
  python scripts/l14_queue.py stage2 --steps N --algos ppo,dqn
  python scripts/l14_queue.py sharing --steps N --algo ppo  # strategy B (regime 'all')
  python scripts/l14_queue.py forecast --steps N --algo ppo --regimes 0,1,2,3 --seeds 0,1,2
  python scripts/l14_queue.py refit --steps N --plan l15/refit_plan.json
  python scripts/l14_queue.py addendum --steps N --algo dqn --plan A1      # exploratory, l13/addendum_A1.json
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from o3c import roles               # noqa: E402

L14 = roles.RESULTS / "l14"
SEEDS = [0, 1, 2, 3, 4]


def run_dir(j):
    return L14 / j["tag"] / j["algo"] / f"r{j['regime']}" / f"seed{j['seed']}"


def cmd(j):
    c = [sys.executable, str(ROOT / "scripts" / "l14_train.py"), "--algo", j["algo"], "--regime", str(j["regime"]),
         "--seed", str(j["seed"]), "--steps", str(j["steps"]), "--forecast", j.get("forecast", "anen"), "--tag", j["tag"]]
    if j.get("refit"):
        c.append("--refit")
    if j.get("no_val"):
        c.append("--no-val")
    if j.get("addendum"):
        c += ["--addendum", j["addendum"]]
    return c


def keep_awake():
    """Ask Windows not to sleep while THIS process runs (SetThreadExecutionState ES_CONTINUOUS | ES_SYSTEM_REQUIRED); the
    request ends with the process. The benchmark lost ~22 h to a sleep in the middle of a run."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:          # noqa: BLE001  (not Windows)
        pass


def run_queue(jobs, parallel):
    keep_awake()
    todo = [j for j in jobs if not (run_dir(j) / "best.json").exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run, {parallel} at a time", flush=True)
    live = []
    t0 = time.time()
    while todo or live:
        while todo and len(live) < parallel:
            j = todo.pop(0)
            d = run_dir(j)
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / "train.log", "w")
            live.append((j, subprocess.Popen(cmd(j), stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log, time.time()))
        for item in list(live):
            j, p, log, ts = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                ok = (run_dir(j) / "best.json").exists()
                print(f"{'done' if ok else 'FAILED'} {j['tag']}/{j['algo']}/r{j['regime']}/seed{j['seed']} "
                      f"rc={p.returncode} {time.time() - ts:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--algos", default="ppo,dqn,sac,rppo")
    ap.add_argument("--algo", default="ppo")
    ap.add_argument("--regimes", default="0,1,2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--plan", default="")
    a = ap.parse_args()
    algos = a.algos.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.stage == "benchmark":
        jobs = [{"tag": "benchmark", "algo": al, "regime": 1, "seed": 0, "steps": 50000, "no_val": True} for al in algos]
    elif a.stage == "stage1":
        jobs = [{"tag": "main", "algo": al, "regime": k, "seed": s, "steps": a.steps}
                for s in SEEDS for k in (1, 3) for al in algos]
    elif a.stage == "stage2":
        jobs = [{"tag": "main", "algo": al, "regime": k, "seed": s, "steps": a.steps}
                for s in SEEDS for k in (0, 2) for al in algos]
    elif a.stage == "sharing":
        jobs = [{"tag": "sharingB", "algo": a.algo, "regime": "all", "seed": s, "steps": a.steps} for s in SEEDS]
    elif a.stage == "forecast":
        jobs = [{"tag": f"fc_{m}", "algo": a.algo, "regime": int(k), "seed": s, "steps": a.steps, "forecast": m}
                for m in ("none", "smart", "perfect") for k in a.regimes.split(",") for s in seeds]
    elif a.stage == "addendum":
        ad = json.loads((roles.RESULTS / "l13" / f"addendum_{a.plan}.json").read_text())
        jobs = [{"tag": f"x{a.plan}", "algo": a.algo, "regime": k, "seed": s, "steps": a.steps, "addendum": a.plan}
                for s in SEEDS for k in ad["regimes"]]
    elif a.stage == "refit":
        plan = json.loads(Path(a.plan).read_text())
        jobs = [{"tag": "refit", "algo": p["algo"], "regime": p["regime"], "seed": s, "steps": a.steps, "refit": True,
                 "forecast": p.get("forecast", "anen")} for p in plan for s in SEEDS]
    else:
        sys.exit(a.stage)
    run_queue(jobs, a.parallel)


if __name__ == "__main__":
    main()
