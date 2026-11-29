"""
o3c/roles.py
============
Objective 3's year roles and its one-shot test lock on the 100 L plant at 175 L/day (plan R3, 7.1, 7.5, R20).

    2016-2019  train        policy learning, normalisation, forecaster archive (+ member points)
    2020-2021  validate     reward checks, rule tuning, checkpoint / algorithm / forecaster selection, O3 band
    2022-2023  extra_train  extra training fold and the final refit (allowed: the O2 design is frozen and locked)
    2024-2025  report       report-only, readable only AFTER the O3 test lock exists (project-exposed years)
    2006-2010  test         the one-shot confirmatory test, readable only while this process holds the O3 lock

The lock lives under results/common100L_<plant hash>/ (keyed to the hardware hash, plan 7.5; the 175 L/day plant is
2a12f61b697e, so a lock taken on any other plant or demand never applies here). The legacy 50 L lock
(uttarakhand/legacy_50L/results/o3_test.lock) and O2's own lock (o2_frozen/results/locks/) are never used here.
This is a guard rail against accidents, not security; deleting a lock must be logged in docs/PROGRESS_COMMON100L.md.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from o3c import bridge as br
from src.io_utils import drop_leap_day   # noqa: E402  (O2 path set up by the bridge)

MEDOIDS = {0: "UKP_0014", 1: "UKP_0029", 2: "UKP_0025", 3: "UKP_0041"}
YEAR_ROLES = {**{y: "train" for y in range(2016, 2020)},
              **{y: "validate" for y in (2020, 2021)},
              **{y: "extra_train" for y in (2022, 2023)},
              **{y: "report" for y in (2024, 2025)},
              **{y: "test" for y in range(2006, 2011)}}
PURPOSES = ("train", "validate", "extra_train", "report", "test")

WEATHER_DIR = br.O2_ROOT / "data" / "weather" / "point_years" / "uttarakhand"
RESULTS = br.C_ROOT / "results" / f"common100L_{br.load_config()['plant_hash']}"
LOCK_PATH = RESULTS / "o3_test.lock"
EXPOSURE = ("2006-2010 was used by Objective 2 twice (the one-shot test on the 100 L/day plant, water-only verdict, and "
            "the one-shot confirmatory test on this 175 L/day plant, run o2test_ddcba14a8015) and by the OLD (50 L) "
            "Uttarakhand Objective 3 test and its post-lock exploratory runs; 2022-2025 were O2 report-only years and "
            "2024-2025 the legacy O2 held-out test. Old results were excluded from every new selection, but the "
            "evaluation is not project-blind (plan 1.5, 7.2).")


class O3LockError(PermissionError):
    pass


_lock_held = False
_lock_attached = False


def role_of(year: int) -> str:
    try:
        return YEAR_ROLES[int(year)]
    except KeyError:
        raise ValueError(f"year {year} has no O3 role") from None


def years_for(purpose: str) -> list[int]:
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}")
    return sorted(y for y, r in YEAR_ROLES.items() if r == purpose)


def member_points(regime: int) -> list[str]:
    inv = pd.read_csv(WEATHER_DIR.parent / "member_inventory.csv")
    return sorted(set(inv[(inv.cluster_id == regime) & inv.accepted].point_id))


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(br.C_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                       # noqa: BLE001
        return "unknown"


def acquire_o3_test_lock(run_id: str, fingerprint: str, selection_record: str, input_manifest_sha256: str) -> Path:
    """Exclusive-create the O3 test lock. A second attempt fails closed (plan 7.5)."""
    global _lock_held
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise O3LockError(f"O3 test already run (lock {LOCK_PATH}): {LOCK_PATH.read_text()[:300]}") from None
    with os.fdopen(fd, "w") as fh:
        json.dump({"run_id": run_id, "fingerprint": fingerprint, "selection_record": selection_record,
                   "input_manifest_sha256": input_manifest_sha256, "o3_config_sha256": br.config_hash(),
                   "plant_hash": br.load_config()["plant_hash"], "code_commit": _commit(), "exposure": EXPOSURE,
                   "utc": datetime.now(timezone.utc).isoformat()}, fh, indent=1)
    _lock_held = True
    return LOCK_PATH


def join_o3_test_lock(run_id: str) -> dict:
    """A worker process of the one-shot test JOINS the parent's run: allowed only if the lock exists and carries this run id
    (as O2's roles.join_test_lock). Never creates a lock."""
    global _lock_held
    if not LOCK_PATH.exists():
        raise O3LockError("no O3 test lock: a worker can only join a run the parent has locked")
    rec = json.loads(LOCK_PATH.read_text())
    if rec.get("run_id") != run_id:
        raise O3LockError(f"lock run id {rec.get('run_id')} != {run_id}")
    _lock_held = True
    return rec


def attach_existing_lock(expected_fingerprint: str) -> dict:
    """After the one-shot test: allow REPORT-year reads (2024-2025) for exactly the frozen policy set. Never creates a lock
    and never re-opens the test years."""
    global _lock_attached
    if not LOCK_PATH.exists():
        raise O3LockError("no O3 test lock yet: report years are readable only after the one-shot test")
    rec = json.loads(LOCK_PATH.read_text())
    if rec.get("fingerprint") != expected_fingerprint:
        raise O3LockError(f"lock fingerprint {rec.get('fingerprint')} != {expected_fingerprint}")
    _lock_attached = True
    return rec


def weather_path(regime: int, year: int, point: str | None = None) -> Path:
    return WEATHER_DIR / f"cluster{regime}_{point or MEDOIDS[regime]}_{year}.csv"


def load_weather(regime: int, year: int, purpose: str, point: str | None = None) -> pd.DataFrame:
    """Hourly weather (8760 h, 29 Feb removed) of the regime's medoid (or a member point), refusing any role mismatch."""
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}, got {purpose!r}")
    role = role_of(year)
    if role != purpose:
        raise PermissionError(f"year {year} is a '{role}' year and may not be used for '{purpose}'")
    if role == "test" and not _lock_held:
        raise O3LockError("test years (2006-2010) can only be loaded after acquire_o3_test_lock() in this process")
    if role == "report" and not (_lock_held or _lock_attached):
        raise O3LockError("report years (2024-2025) can only be loaded after the O3 test lock exists")
    path = weather_path(regime, year, point)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    return drop_leap_day(df.sort_values("timestamp_utc").reset_index(drop=True))
