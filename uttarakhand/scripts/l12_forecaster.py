"""
scripts/l12_forecaster.py -- L12 (plan 10.3, gate G9): tune, freeze, release-test and score the analog-ensemble forecaster.

  tune    K in {10, 20, 30, 50} x w in {0, 0.25, 0.5}: mean CRPS over horizons 1-6 (daytime targets) on 2020-2021 with the
          archive 2016-2019 (medoid + member points), per regime; the grid point with the lowest CRPS pooled over the four
          regimes is frozen (identical in every regime). Writes l12/anen_tuning.csv.
  freeze  K, w written to l12/anen_frozen.json; the archive is then extended to 2016-2023 (medoid; members 2016-2019).
  release F4 per regime and horizon on 2020-2021 (forecast from the FINAL archive, leave-one-year-out): an hourly output is
          released only if its RMSE skill against smart persistence is > 0 and the lower 95 % day-block bootstrap bound is > 0;
          D+1 mean Kc is released only if it beats the climatology-persistence mix (0.5 x today's mean Kc + 0.5 x the archive's
          day-of-year +-30 d climatology). Writes the 'released' masks into anen_frozen.json.
  scores  F5 per regime, horizon and season on 2020-2021: skill, rRMSE, MAE, bias, CRPS, 10-90 % coverage, PIT histogram
          -> l12/anen_scores.csv, l12/anen_pit.csv
Usage: python scripts/l12_forecaster.py tune|freeze|release|scores
"""
import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import anen                       # noqa: E402
from o3c import roles                      # noqa: E402
from o3c.forecast import smart_kc          # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)
KS, WS = [10, 20, 30, 50], [0.0, 0.25, 0.5]
VAL = roles.years_for("validate")
OUT = anen.L12


def truth(df):
    """Observed GHI at tau+1..tau+6, the daytime mask and the smart-persistence forecast."""
    n = len(df)
    ghi, cs = df["ghi"].to_numpy(), df["cs"].to_numpy()
    Y = np.full((n, anen.H), np.nan)
    C = np.zeros((n, anen.H))
    for h in range(1, anen.H + 1):
        Y[:n - h, h - 1] = ghi[h:]
        C[:n - h, h - 1] = cs[h:]
    kc = smart_kc(ghi, cs)                    # kc[t] uses hour t-1: the smart forecast issued at tau = t-1
    kc_tau = np.r_[kc[1:], kc[-1]]
    SP = kc_tau[:, None] * C
    mask = (C > anen.CS_TARGET) & np.isfinite(Y)
    return Y, SP, mask


def crps(G, y):
    """Ensemble CRPS per (row, horizon): mean|X - y| - 0.5 mean|X - X'|."""
    a = np.abs(G - y[:, None, :]).mean(axis=1)
    b = np.abs(G[:, :, None, :] - G[:, None, :, :]).mean(axis=(1, 2))
    return a - 0.5 * b


def tune():
    rows = []
    for k in range(4):
        arc = anen.build_archive(k, False)
        for y in VAL:
            df = anen.frame(k, y, "validate")
            Y, SP, mask = truth(df)
            for K, w in itertools.product(KS, WS):
                M, _ = anen.forecast_year(arc, df, K, w, exclude_year=y)
                G = anen.to_ghi(df, M)
                c = crps(G, np.nan_to_num(Y))
                rows.append({"regime": k, "year": y, "K": K, "w": w, "crps": float(c[mask].mean()),
                             "rmse": float(np.sqrt(((G.mean(1) - Y)[mask] ** 2).mean())),
                             "rmse_smart": float(np.sqrt(((SP - Y)[mask] ** 2).mean())), "n": int(mask.sum())})
                print(k, y, K, w, round(rows[-1]["crps"], 2), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "anen_tuning.csv", index=False)


def freeze():
    t = pd.read_csv(OUT / "anen_tuning.csv")
    g = t.groupby(["K", "w"]).apply(lambda d: np.average(d.crps, weights=d.n)).sort_values()
    K, w = g.index[0]
    spec = {"K": int(K), "w": float(w), "criterion": "lowest mean CRPS over horizons 1-6, 2020-2021, archive 2016-2019, pooled",
            "crps_pooled": float(g.iloc[0]), "archive_final": "2016-2023 medoid + member points 2016-2019",
            "released": {str(k): [False] * anen.H for k in range(4)}, "released_d1": {str(k): False for k in range(4)}}
    anen.FROZEN.write_text(json.dumps(spec, indent=1))
    print(spec)


def _boot_skill(err_f, err_r, day, n=1000, seed=0):
    """Day-block bootstrap of the RMSE skill 1 - RMSE_f / RMSE_ref."""
    rng = np.random.default_rng(seed)
    days = np.unique(day)
    sf = pd.Series(err_f ** 2).groupby(day).sum().reindex(days).to_numpy()
    sr = pd.Series(err_r ** 2).groupby(day).sum().reindex(days).to_numpy()
    cn = pd.Series(np.ones_like(err_f)).groupby(day).sum().reindex(days).to_numpy()
    out = []
    for _ in range(n):
        i = rng.integers(0, len(days), len(days))
        out.append(1 - np.sqrt(sf[i].sum() / cn[i].sum()) / np.sqrt(sr[i].sum() / cn[i].sum()))
    return float(np.quantile(out, 0.025))


def _collect(k):
    """Final-archive forecasts on the validation years (leave-one-year-out, via the cache)."""
    parts = []
    for y in VAL:
        df = anen.frame(k, y, "validate")
        fc = anen.year_forecast(k, y, "validate")
        Y, SP, mask = truth(df)
        parts.append((y, df, fc, Y, SP, mask))
    return parts


def release():
    spec = anen.frozen_spec()
    rows = []
    for k in range(4):
        parts = _collect(k)
        rel = []
        for h in range(anen.H):
            ef, er, dd = [], [], []
            for y, df, fc, Y, SP, mask in parts:
                m = mask[:, h]
                ef.append((fc["mean"][:, h] - Y[:, h])[m])
                er.append((SP[:, h] - Y[:, h])[m])
                dd.append(df["day"].to_numpy()[m] + 1000 * y)
            ef, er, dd = map(np.concatenate, (ef, er, dd))
            skill = 1 - np.sqrt((ef ** 2).mean()) / np.sqrt((er ** 2).mean())
            lo = _boot_skill(ef, er, dd)
            rel.append(bool(skill > 0 and lo > 0))
            rows.append({"regime": k, "horizon_h": h + 1, "skill_vs_smart": skill, "skill_lo95": lo, "released": rel[-1]})
        # D+1 mean Kc vs the climatology-persistence mix
        ef, er = [], []
        arc = anen.build_archive(k, True)
        for y, df, fc, Y, SP, mask in parts:
            cs, ghi, day, doy = df["cs"].to_numpy(), df["ghi"].to_numpy(), df["day"].to_numpy(), df["doy"].to_numpy()
            dm = (pd.Series(np.where(cs > anen.CS_ISSUE, ghi, 0)).groupby(day).sum()
                  / pd.Series(np.where(cs > anen.CS_ISSUE, cs, 0)).groupby(day).sum())
            last = np.flatnonzero(np.r_[np.diff(day) != 0, True])            # last hour of each day: issue the D+1 forecast
            arc_day = (pd.Series(np.where(arc.df.cs > anen.CS_ISSUE, arc.df.ghi, 0)).groupby([arc.df.year, arc.df.point,
                                                                                               arc.df.day]).sum()
                       / pd.Series(np.where(arc.df.cs > anen.CS_ISSUE, arc.df.cs, 0)).groupby([arc.df.year, arc.df.point,
                                                                                                 arc.df.day]).sum())
            arc_doy = arc.df.groupby([arc.df.year, arc.df.point, arc.df.day]).doy.first()
            for i in last[:-1]:
                d = day[i]
                obs = dm.get(d + 1, np.nan)
                if not np.isfinite(obs):
                    continue
                dz = np.abs(((arc_doy.to_numpy() - doy[i] + 182) % 365) - 182) <= 30
                clim = np.nanmean(arc_day.to_numpy()[dz & (arc_doy.index.get_level_values(0) != y)])
                ref = 0.5 * dm.get(d, clim) + 0.5 * clim
                ef.append(fc["d1_kc"][i] - obs)
                er.append(ref - obs)
        ef, er = np.array(ef), np.array(er)
        ok = np.isfinite(ef) & np.isfinite(er)
        s1 = 1 - np.sqrt((ef[ok] ** 2).mean()) / np.sqrt((er[ok] ** 2).mean())
        lo1 = _boot_skill(ef[ok], er[ok], np.arange(ok.sum()))
        rows.append({"regime": k, "horizon_h": "D+1", "skill_vs_smart": s1, "skill_lo95": lo1, "released": bool(s1 > 0 and lo1 > 0)})
        spec["released"][str(k)] = rel
        spec["released_d1"][str(k)] = bool(s1 > 0 and lo1 > 0)
    anen.FROZEN.write_text(json.dumps(spec, indent=1))
    pd.DataFrame(rows).to_csv(OUT / "anen_release_F4.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def scores():
    rows, pit = [], []
    for k in range(4):
        spec = anen.frozen_spec()
        arc = anen.build_archive(k, True)
        for y, df, fc, Y, SP, mask in _collect(k):
            M, _ = anen.forecast_year(arc, df, spec["K"], spec["w"], exclude_year=y)
            G = anen.to_ghi(df, M)
            c = crps(G, np.nan_to_num(Y))
            month = pd.to_datetime(roles.load_weather(k, y, "validate")["local_date"].astype(str)).dt.month.to_numpy()
            season = np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8, 9])],
                               ["winter", "pre-monsoon", "monsoon"], "post-monsoon")
            for h in range(anen.H):
                for s in ["all", "winter", "pre-monsoon", "monsoon", "post-monsoon"]:
                    m = mask[:, h] & ((season == s) if s != "all" else True)
                    if m.sum() < 30:
                        continue
                    e, r = fc["mean"][m, h] - Y[m, h], SP[m, h] - Y[m, h]
                    rows.append({"regime": k, "year": y, "horizon_h": h + 1, "season": s, "n": int(m.sum()),
                                 "skill_vs_smart": 1 - np.sqrt((e ** 2).mean()) / np.sqrt((r ** 2).mean()),
                                 "rRMSE": np.sqrt((e ** 2).mean()) / Y[m, h].mean(), "MAE": np.abs(e).mean(),
                                 "bias": e.mean(), "CRPS": c[m, h].mean(),
                                 "cov_10_90": float(((Y[m, h] >= fc["q10"][m, h]) & (Y[m, h] <= fc["q90"][m, h])).mean())})
                m = mask[:, h]
                ranks = (G[m, :, h] < Y[m, h][:, None]).mean(axis=1)
                hist = np.histogram(ranks, bins=10, range=(0, 1))[0]
                pit.append({"regime": k, "year": y, "horizon_h": h + 1, **{f"bin{i}": int(v) for i, v in enumerate(hist)}})
    pd.DataFrame(rows).to_csv(OUT / "anen_scores.csv", index=False)
    pd.DataFrame(pit).to_csv(OUT / "anen_pit.csv", index=False)
    print(pd.DataFrame(rows).query("season == 'all'").groupby(["regime", "horizon_h"])[["skill_vs_smart", "CRPS", "cov_10_90"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "freeze", "release", "scores"])
    {"tune": tune, "freeze": freeze, "release": release, "scores": scores}[ap.parse_args().stage]()
