"""
scripts/report.py -- result tables and figures for docs/FINDINGS_COMMON100L.md, built only from the result CSVs (every number in
the findings traces to a file here). Writes results/.../report/*.csv and results/.../report/plots/*.png.
Usage: python scripts/report.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from o3c import roles                       # noqa: E402

R = roles.RESULTS
OUT = R / "report"
PLOTS = OUT / "plots"
COLS = ["E_del_annual_kWh", "E_del_window_kWh", "E_del_annual_50C_kWh", "shield_h", "hours_pcm_ge_60C", "hours_top_ge_70C",
        "sun_bypass_h", "hyg_share_days", "hyg_longest_gap_days", "hours_over_limit", "n_hard_violations"]


def table(df, by=("regime", "controller")):
    have = [c for c in COLS if c in df.columns]
    t = df.groupby(list(by))[have].mean().reset_index()
    keys = [c for c in by if c != "controller"]             # B0 of the same regime (and reset, ...)
    b0 = t[t.controller == "B0"].set_index(keys)
    key = (lambda r: tuple(r[c] for c in keys)) if len(keys) > 1 else (lambda r: r[keys[0]])
    t["delivery_vs_B0"] = t.apply(lambda r: r.E_del_annual_kWh / b0.loc[key(r), "E_del_annual_kWh"], axis=1)
    t["shield_cut_h"] = t.apply(lambda r: b0.loc[key(r), "shield_h"] - r.shield_h, axis=1)
    t["hyg_vs_B0"] = t.apply(lambda r: r.hyg_share_days - b0.loc[key(r), "hyg_share_days"], axis=1)
    return t


def validation_table():
    parts = [pd.read_csv(R / "l11" / "baselines_validate.csv")]
    for f in ("oracle_validate.csv", "mpc_validate.csv"):
        if (R / "l11" / f).exists():
            parts.append(pd.read_csv(R / "l11" / f))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.reset == "fully_solid"]
    t = table(d)
    c = R / "l15" / "candidates_validate.csv"
    if c.exists():
        cd = pd.read_csv(c)
        cd = cd[cd.cid != "B0"].rename(columns={"cid": "controller"})
        cm = cd.groupby(["regime", "controller", "seed"])[[x for x in COLS if x in cd]].mean().reset_index()
        med = cm.groupby(["regime", "controller"]).median(numeric_only=True).reset_index().drop(columns="seed")
        b0 = t[t.controller == "B0"].set_index("regime")
        med["delivery_vs_B0"] = med.apply(lambda r: r.E_del_annual_kWh / b0.loc[r.regime, "E_del_annual_kWh"], axis=1)
        med["shield_cut_h"] = med.apply(lambda r: b0.loc[r.regime, "shield_h"] - r.shield_h, axis=1)
        med["hyg_vs_B0"] = med.apply(lambda r: r.hyg_share_days - b0.loc[r.regime, "hyg_share_days"], axis=1)
        med["controller"] = med.controller + " (median of 5 seeds)"
        t = pd.concat([t, med], ignore_index=True)
    return t.sort_values(["regime", "controller"])


def headroom(t):
    rows = []
    for k, g in t.groupby("regime"):
        g = g.set_index("controller")
        if "oracle_shield" not in g.index:
            continue
        rows.append({"regime": k, "B0_E_del_kWh": g.loc["B0", "E_del_annual_kWh"], "B0_shield_h": g.loc["B0", "shield_h"],
                     "H2_delivery_kWh (oracle_del - B0)": g.loc["oracle_del", "E_del_annual_kWh"] - g.loc["B0", "E_del_annual_kWh"],
                     "H2_shield_cut_h (oracle_shield)": g.loc["oracle_shield", "shield_cut_h"],
                     "oracle_shield_delivery_vs_B0": g.loc["oracle_shield", "delivery_vs_B0"],
                     "H2_window_kWh (oracle_del - B0)": g.loc["oracle_del", "E_del_window_kWh"] - g.loc["B0", "E_del_window_kWh"]})
    return pd.DataFrame(rows)


def plots(t, test=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharey=False)
    for k, ax in enumerate(axes):
        g = t[t.regime == k]
        for _, r in g.iterrows():
            ax.scatter(r.delivery_vs_B0 * 100, r.shield_h, s=50)
            ax.annotate(str(r.controller).replace(" (median of 5 seeds)", "*"), (r.delivery_vs_B0 * 100, r.shield_h), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        ax.axvline(95, ls=":", c="k")
        ax.set_title(f"regime {k} (validation 2020-2021)")
        ax.set_xlabel("annual 45 C delivery, % of B0")
        ax.set_ylabel("shield hours per year")
        ax.grid(alpha=0.3)
    fig.suptitle("Controllers on the 100 L / 175 L/day plant: delivery vs shield hours (dotted: R12 95 % rule; * median of 5 seeds)")
    fig.tight_layout()
    fig.savefig(PLOTS / "validation_tradeoff.png", dpi=120)
    plt.close(fig)
    if test is not None:
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        for ax, (m, lab) in zip(axes, [("delivery_vs_B0", "annual delivery vs B0"), ("shield_h", "shield h/yr"),
                                       ("hyg_share_days", "hygiene share of days")]):
            p = test.pivot(index="regime", columns="controller", values=m)
            p.plot.bar(ax=ax, width=0.85)
            ax.set_title(f"one-shot test 2006-2010: {lab}")
            ax.grid(alpha=0.3, axis="y")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(PLOTS / "test_2006_2010.png", dpi=120)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = validation_table()
    t.to_csv(OUT / "validation_controllers.csv", index=False)
    h = headroom(t)
    h.to_csv(OUT / "h2_headroom.csv", index=False)
    test = None
    if (R / "l16" / "test_2006_2010.csv").exists():
        d = pd.read_csv(R / "l16" / "test_2006_2010.csv")
        test = table(d[d.reset == "fully_solid"])
        test.to_csv(OUT / "test_controllers.csv", index=False)
        table(d, by=("regime", "controller", "reset")).to_csv(OUT / "test_controllers_by_reset.csv", index=False)
        per_year = d[d.reset == "fully_solid"].groupby(["regime", "controller", "year"])[["E_del_annual_kWh", "shield_h",
                                                                                         "hyg_share_days"]].mean()
        per_year.to_csv(OUT / "test_per_year.csv")
    if (R / "l16" / "report_2024_2025.csv").exists():
        d = pd.read_csv(R / "l16" / "report_2024_2025.csv")
        table(d[d.reset == "fully_solid"]).to_csv(OUT / "report_years_controllers.csv", index=False)
    if (R / "l16" / "stress.csv").exists():
        s = pd.read_csv(R / "l16" / "stress.csv")
        st = s.groupby(["regime", "case", "controller"])[["E_del_annual_kWh", "shield_h", "hyg_share_days", "hours_over_limit",
                                                          "n_failsafe", "n_ood"]].mean().reset_index()
        st.to_csv(OUT / "stress_summary.csv", index=False)
    plots(t, test)
    print(t.round(3).to_string())
    print(h.round(2).to_string())


if __name__ == "__main__":
    main()
