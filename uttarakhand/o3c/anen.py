"""
o3c/anen.py
===========
L12 (plan 10.3): analog-ensemble (AnEn) GHI forecaster on the clear-sky index Kc = GHI / GHI_clearsky (the stored NASA POWER
clear-sky column, never pvlib), per point, identical in every state.

Issue time tau = the last measured hour (decision hour t = tau + 1). Predictors at tau:
  Kc group (weight 1):        Kc(tau), Kc(tau-1), Kc(tau-2), each held at its last daytime value through the night
  weather group (weight w):   T_amb, RH, PS (NASA POWER PS, data/weather_supp_ps/), PS(tau) - PS(tau-3)
Each predictor is standardised by its archive SD; distance^2 = sum Kc-group d^2 + w * sum weather-group d^2.
Candidates: archive hours within +-1 h of tau's local hour and +-30 days of its day of year, never from the forecast year
(leave-one-year-out for training forecasts; test and report years are never in the archive).
Outputs: hourly GHI for t .. t+5 (horizons 1-6): ensemble members (K), mean, 10 / 50 / 90 % quantiles; a target hour with
GHI_cs <= 20 W/m2 is 0. D+1 summary: mean daytime Kc of the next local day, its daily GHI, 10-90 % width.
Beyond horizon 6 (MPC only) the forecast holds the horizon-6 Kc for the rest of the day and uses the D+1 mean Kc next day.
Tuning grid, release rule F4 and scores F5: scripts/l12_forecaster.py; frozen spec: results/.../l12/anen_frozen.json.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from o3c import bridge as br
from o3c import roles

H = 6
CS_ISSUE, CS_TARGET = 50.0, 20.0
PS_DIR = br.C_ROOT / "data" / "weather_supp_ps" / "raw"
KC_CLIP = (0.0, 1.2)
L12 = roles.RESULTS / "l12"
FROZEN = L12 / "anen_frozen.json"
CACHE = L12 / "fc_cache"


def _ps(point: str, year: int) -> pd.Series:
    d = json.loads((PS_DIR / f"ps_{point}_{year}.json").read_text())["properties"]["parameter"]["PS"]
    idx = pd.to_datetime(list(d.keys()), format="%Y%m%d%H", utc=True)
    s = pd.Series([np.nan if (v is None or v <= -900) else float(v) for v in d.values()], index=idx)
    return s


def frame(regime: int, year: int, purpose: str, point: str | None = None) -> pd.DataFrame:
    """The point-year's weather (role-checked) with PS merged by UTC hour and the derived Kc fields."""
    w = roles.load_weather(regime, year, purpose, point=point)
    pid = point or roles.MEDOIDS[regime]
    ts = pd.to_datetime(w["timestamp_utc"], utc=True)
    ps = _ps(pid, year).reindex(ts).to_numpy()
    if np.isnan(ps).any():
        ps = pd.Series(ps).interpolate(limit_direction="both").to_numpy()
    cs = w["GHI_clearsky_Wm2"].to_numpy(float)
    ghi = w["GHI_Wm2"].to_numpy(float)
    kc_raw = np.where(cs > CS_ISSUE, np.clip(ghi / np.maximum(cs, 1e-9), *KC_CLIP), np.nan)
    kc_held = pd.Series(kc_raw).ffill().fillna(1.0).to_numpy()
    local = pd.to_datetime(w["local_date"].astype(str))
    return pd.DataFrame({"year": year, "point": pid, "ghi": ghi, "cs": cs, "kc_raw": kc_raw, "kc": kc_held,
                         "T": w["T_amb_C"].to_numpy(float), "RH": w["RH_pct"].to_numpy(float), "PS": ps,
                         "hour": w["local_hour"].to_numpy(int), "doy": local.dt.dayofyear.to_numpy(int),
                         "day": np.unique(local, return_inverse=True)[1]})


def features(df: pd.DataFrame) -> np.ndarray:
    kc = df["kc"].to_numpy()
    ps = df["PS"].to_numpy()
    lag = lambda a, k: np.r_[np.full(k, a[0]), a[:-k]] if k else a          # noqa: E731
    return np.column_stack([kc, lag(kc, 1), lag(kc, 2), df["T"].to_numpy(), df["RH"].to_numpy(), ps, ps - lag(ps, 3)])


def targets(df: pd.DataFrame):
    """Kc at tau+1..tau+6 (NaN where GHI_cs <= 20) and the next local day's mean daytime Kc."""
    n = len(df)
    cs, ghi = df["cs"].to_numpy(), df["ghi"].to_numpy()
    kc_t = np.where(cs > CS_TARGET, np.clip(ghi / np.maximum(cs, 1e-9), *KC_CLIP), np.nan)
    Y = np.full((n, H), np.nan)
    for h in range(1, H + 1):
        Y[:n - h, h - 1] = kc_t[h:]
    day = df["day"].to_numpy()
    dmean = pd.Series(np.where(cs > CS_ISSUE, ghi, np.nan)).groupby(day).sum() / \
        pd.Series(np.where(cs > CS_ISSUE, cs, np.nan)).groupby(day).sum()
    nxt = dmean.reindex(day + 1).to_numpy()
    return Y, nxt


class Archive:
    def __init__(self, frames: list[pd.DataFrame]):
        self.df = pd.concat(frames, ignore_index=True)
        self.X = np.vstack([features(f) for f in frames])
        ys = [targets(f) for f in frames]
        self.Y = np.vstack([y for y, _ in ys])
        self.D1 = np.concatenate([d for _, d in ys])
        self.sd = np.nanstd(self.X, axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        self.hour = self.df["hour"].to_numpy()
        self.doy = self.df["doy"].to_numpy()
        self.year = self.df["year"].to_numpy()
        self.ok = np.isfinite(self.Y).any(axis=1) | (self.df["cs"].to_numpy() <= CS_ISSUE)


def forecast_year(arc: Archive, df: pd.DataFrame, K: int, w: float, exclude_year: int | None = None):
    """Per issue hour tau: members (n, K, 6) of Kc, and the D+1 mean-Kc members (n, K)."""
    X = features(df)
    n = len(df)
    hours, doys = df["hour"].to_numpy(), df["doy"].to_numpy()
    wt = np.array([1, 1, 1, w, w, w, w], dtype=float)
    M = np.full((n, K, H), np.nan)
    D = np.full((n, K), np.nan)
    keep = arc.ok & (arc.year != exclude_year) if exclude_year is not None else arc.ok
    for hr in range(24):
        hmask = keep & (np.abs(((arc.hour - hr + 12) % 24) - 12) <= 1)
        rows = np.flatnonzero(hours == hr)
        cand = np.flatnonzero(hmask)
        if not len(rows) or not len(cand):
            continue
        Xc = arc.X[cand] / arc.sd
        for r in rows:
            dd = np.abs(((arc.doy[cand] - doys[r] + 182) % 365) - 182) <= 30
            c = cand[dd]
            if not len(c):
                continue
            diff = (Xc[dd] - X[r] / arc.sd) ** 2
            dist = diff @ wt
            k = min(K, len(c))
            sel = np.argpartition(dist, k - 1)[:k] if len(c) > k else np.arange(len(c))
            M[r, :k] = arc.Y[c[sel]]
            D[r, :k] = arc.D1[c[sel]]
    return M, D


def to_ghi(df: pd.DataFrame, M: np.ndarray) -> np.ndarray:
    """Kc members -> GHI members for hours tau+1..tau+6 (0 where GHI_cs(target) <= 20)."""
    n = len(df)
    cs = df["cs"].to_numpy()
    G = np.zeros_like(M)
    for h in range(1, H + 1):
        cst = np.r_[cs[h:], np.zeros(h)]
        G[:, :, h - 1] = np.where(cst[:, None] > CS_TARGET, np.nan_to_num(M[:, :, h - 1], nan=np.nan) * cst[:, None], 0.0)
    # members with no analog for a daytime target (NaN) fall back to the ensemble mean of that hour
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(G, axis=1, keepdims=True)
    G = np.where(np.isnan(G), np.nan_to_num(mean), G)
    return G


def archive_spec(final: bool):
    """(year, purpose) list of the archive: 2016-2019 medoid + members while tuning; 2016-2023 medoid (+ members 2016-2019)
    once K and w are frozen (plan 10.3)."""
    yrs = [(y, "train") for y in roles.years_for("train")]
    if final:
        yrs += [(y, "validate") for y in roles.years_for("validate")] + [(y, "extra_train") for y in roles.years_for("extra_train")]
    return yrs


@lru_cache(maxsize=8)
def build_archive(regime: int, final: bool) -> Archive:
    frames = []
    for y, purpose in archive_spec(final):
        frames.append(frame(regime, y, purpose))
        if purpose == "train":
            frames += [frame(regime, y, purpose, point=m) for m in roles.member_points(regime)]
    return Archive(frames)


def frozen_spec() -> dict:
    if not FROZEN.exists():
        raise RuntimeError("AnEn not frozen yet (run scripts/l12_forecaster.py tune)")
    return json.loads(FROZEN.read_text())


def year_forecast(regime: int, year: int, purpose: str, point: str | None = None) -> dict:
    """Frozen-AnEn forecasts for a whole point-year (cached): GHI mean / q10 / q90 (n, 6), D+1 mean Kc (n,), released mask."""
    spec = frozen_spec()
    pid = point or roles.MEDOIDS[regime]
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"r{regime}_{pid}_{year}_K{spec['K']}_w{spec['w']}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    df = frame(regime, year, purpose, point)
    arc = build_archive(regime, True)
    M, D = forecast_year(arc, df, spec["K"], spec["w"], exclude_year=year)
    G = to_ghi(df, M)
    out = {"mean": G.mean(axis=1), "q10": np.quantile(G, 0.1, axis=1), "q90": np.quantile(G, 0.9, axis=1),
           "d1_kc": np.nanmean(D, axis=1), "d1_kc_q10": np.nanquantile(D, 0.1, axis=1),
           "d1_kc_q90": np.nanquantile(D, 0.9, axis=1)}
    np.savez_compressed(f, **out)
    return out


class AnEnForecaster:
    """Episode forecaster (o3c/forecast.py interface). Released horizons (F4) use AnEn; the others smart persistence."""
    mode = "anen"

    def __init__(self, fc: dict, ghi_cs: np.ndarray, smart_kc: np.ndarray, released: list[bool], day: np.ndarray):
        self.fc, self.cs, self.kc, self.released, self.day = fc, ghi_cs, smart_kc, list(released), day

    @classmethod
    def for_episode(cls, ep):
        from o3c.forecast import smart_kc
        y = int(ep.weather["year"].iloc[0])
        role = roles.role_of(y)
        fc = year_forecast(ep.regime, y, role, point=str(ep.weather["point_id"].iloc[0]))
        rel = frozen_spec()["released"][str(ep.regime)]
        return cls(fc, ep.ghi_cs, smart_kc(ep.ghi_meas, ep.ghi_cs), rel, ep.day)

    def ghi(self, t: int, Hq: int) -> np.ndarray:
        n = len(self.cs)
        out = np.zeros(Hq)
        tau = t - 1
        for k in range(Hq):
            tt = t + k
            if tt >= n:
                break
            if self.cs[tt] <= CS_TARGET:
                continue
            if k < H and tau >= 0 and self.released[k]:
                out[k] = self.fc["mean"][tau, k]
            elif k < H or tau < 0:
                out[k] = self.kc[t] * self.cs[tt]
            else:                                  # beyond horizon 6: hold h6 Kc today, D+1 mean Kc afterwards
                t6 = min(t + H - 1, n - 1)
                kc6 = out[H - 1] / self.cs[t6] if self.cs[t6] > CS_TARGET else self.kc[t]
                d1 = self.fc["d1_kc"][tau] if np.isfinite(self.fc["d1_kc"][tau]) else self.kc[t]
                out[k] = (kc6 if self.day[tt] == self.day[tau] else d1) * self.cs[tt]
        return out

    def spread(self, t: int) -> float:
        tau = t - 1
        if tau < 0:
            return 0.0
        return float(np.mean(self.fc["q90"][tau] - self.fc["q10"][tau]))
