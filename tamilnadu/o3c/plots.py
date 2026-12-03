"""Figures and a static dashboard for the common-plant Objective 3. python -m o3c.plots"""
import base64
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

from o3c import plant as P                           # noqa: E402

OUT = P.ROOT / "results_o3c"
FIG = OUT / "figures"
COL = {"B0": "#7f7f7f", "B1": "#222222", "DQN": "#2a78d6", "PPO": "#1baf7a", "SAC": "#eb6834"}
ORDER = ["B0", "B1", "DQN", "PPO", "SAC"]


def save(fig, name, parts, caption):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=160)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    parts.append(f"<h2>{caption}</h2><img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>")
    plt.close(fig)


def bars(summary, name, parts, caption):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(3)
    present = [c for c in ORDER if c in set(summary.controller)]
    w = 0.8 / len(present)
    for k, c in enumerate(present):
        s = summary[summary.controller == c].set_index("regime")
        ax[0].bar(x + k * w, s.delivered_kWh.reindex([0, 1, 2]), w, label=c, color=COL[c])
        ax[1].bar(x + k * w, s.shield_h.reindex([0, 1, 2]), w, label=c, color=COL[c])
    for a, t in zip(ax, ("Delivered energy up to 45 C [kWh/yr]", "Overheat-guard hours [h/yr]")):
        a.set_title(t)
        a.set_xticks(x + 0.4 - w / 2, [f"regime {r}" for r in (0, 1, 2)])
    ax[0].legend(ncol=5, fontsize=8)
    save(fig, name, parts, caption)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    parts = []

    for fn, name, cap in (("final_summary.csv", "final_years", "Final-report years 2022-23 (pre-registered, run once; 37.5 s, 3 anchors)"),
                          ("validate_confirm_summary.csv", "validate", "Validation years 2020-21 (37.5 s, 3 anchors; used for selection)")):
        if (OUT / fn).exists():
            bars(pd.read_csv(OUT / fn), name, parts, cap)

    if (OUT / "plain_tank_comparison.csv").exists():
        pt = pd.read_csv(OUT / "plain_tank_comparison.csv")
        pt = pt[pt.period.str.startswith("final")]
        shown = (("Plain tank", "Plain tank (no PCM)", "#b9a27a"), ("B0", "PCM, constant flow", COL["B0"]),
                 ("B1", "PCM, simple rule", COL["B1"]), ("SAC", "PCM, SAC (AI)", COL["SAC"]))
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        x = np.arange(3)
        for k, (c, lab, col) in enumerate(shown):
            d = pt[pt.controller == c].set_index("regime").reindex([0, 1, 2])
            for a, key in zip(ax, ("delivered_kWh", "guard_h")):
                b = a.bar(x + k * 0.2, d[key], 0.2, label=lab, color=col)
                a.bar_label(b, fmt="%.0f", fontsize=7)
        for a, t in zip(ax, ("Delivered energy up to 45 C [kWh/yr] (higher is better)",
                             "Overheat-guard hours [h/yr] (lower is better)")):
            a.set_title(t, fontsize=10)
            a.set_xticks(x + 0.3, [f"regime {r}" for r in (0, 1, 2)])
            a.margins(y=0.2)
        ax[0].legend(ncol=2, fontsize=8, loc="upper left")
        save(fig, "plain_tank", parts, "AI-controlled PCM tank against the plain water tank, 2022-23")

    df = pd.read_csv(OUT / "benchmark_all_runs.csv")
    b1 = json.loads((OUT / "b1_selected.json").read_text())
    oracle = pd.read_csv(OUT / "headroom_oracle.csv").groupby("regime")[["g_annual", "shield_h"]].mean()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for r, a in enumerate(ax):
        d = df[df.regime == r]
        for algo in ("dqn", "ppo", "sac"):
            g = d[d.algo == algo]
            a.scatter(100 * g.shield_cut, 100 * g.delivery_vs_b0, color=COL[algo.upper()], label=algo.upper())
        a.scatter(100 * b1[str(r)]["shield_cut"], 100 * b1[str(r)]["delivery_vs_b0"], marker="s", color=COL["B1"], label="B1 rule")
        a.scatter(100 * (1 - oracle.shield_h[r] / b1[str(r)]["b0_shield_h"]), 100 * oracle.g_annual[r] / b1[str(r)]["b0_g_annual"],
                  marker="*", s=140, color="#c0392b", label="near-oracle")
        a.scatter(0, 100, marker="x", color=COL["B0"], label="B0")
        a.axhline(95, color="grey", lw=0.8, ls="--")
        a.set_title(f"regime {r}")
        a.set_xlabel("shield-hour reduction vs B0 [%]")
    ax[0].set_ylabel("delivery vs B0 [%]")
    ax[0].legend(fontsize=7)
    save(fig, "tradeoff_all_seeds", parts, "Every seed (150 s, 2020-21): up and right is better; dashed = 95 % delivery gate")

    fig, ax = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for f in (OUT / "models").glob("*/result.json"):
        d = json.loads(f.read_text())
        h = d["history"]
        s = [m["steps"] / 1000 for m in h]
        ax[0, d["regime"]].plot(s, [100 * m["delivery_vs_b0"] for m in h], color=COL[d["algo"].upper()], alpha=0.5)
        ax[1, d["regime"]].plot(s, [100 * m["shield_cut"] for m in h], color=COL[d["algo"].upper()], alpha=0.5)
    for r in range(3):
        ax[0, r].set_title(f"regime {r}")
        ax[0, r].axhline(95, color="grey", ls="--", lw=0.8)
        ax[1, r].set_xlabel("training steps [thousand]")
    ax[0, 0].set_ylabel("delivery vs B0 [%]")
    ax[1, 0].set_ylabel("shield-hour reduction [%]")
    for algo in ("DQN", "PPO", "SAC"):
        ax[0, 0].plot([], [], color=COL[algo], label=algo)
    ax[0, 0].legend(fontsize=8)
    save(fig, "learning_curves", parts, "Learning curves on the validation years, all seeds")

    from o3c.evaluate import controller
    sel = json.loads((OUT / "selection.json").read_text())
    algo = sel["chosen_algorithm"]
    fig, ax = plt.subplots(3, 3, figsize=(13, 8), sharex=True)
    for r in range(3):
        for name, spec in (("B0", {"kind": "b0"}), ("B1", {"kind": "b1"}), (algo.upper(), sel["picks"][f"{algo}_r{r}"])):
            st = P.Stepper(r, 2020)
            c = controller(spec, r)
            if hasattr(c, "reset"):
                c.reset()
            last, rec = None, []
            for _ in range(24 * 104):
                flow = c if isinstance(c, float) else c.act(st, last)
                last = st.step(flow)
                rec.append((last["flow"], last["t_top"], last["shield_water_h"] + last["shield_pcm_h"]))
            rec = np.array(rec[-96:])
            ax[0, r].step(range(96), rec[:, 0], color=COL[name], label=name)
            ax[1, r].plot(rec[:, 1], color=COL[name])
            ax[2, r].plot(np.cumsum(rec[:, 2]), color=COL[name])
        ax[0, r].set_title(f"regime {r}")
        ax[1, r].axhline(72, color="red", ls=":", lw=0.8)
        ax[2, r].set_xlabel("hour (4 April days, 2020)")
    for a, t in zip(ax[:, 0], ("flow [kg/s]", "top tank [C]", "cumulative guard h")):
        a.set_ylabel(t)
    ax[0, 0].legend(fontsize=8)
    save(fig, "behaviour_4days", parts, f"What the controllers do: B0, B1 and the selected {algo.upper()}")

    tables = ""
    for fn, cap in (("plain_tank_comparison.csv", "Against the plain water tank (post-hoc)"),
                    ("final_summary.csv", "Final-report years 2022-23"), ("validate_confirm_summary.csv", "Validation 2020-21"),
                    ("benchmark_summary.csv", "Benchmark over seeds"), ("fault_stress.csv", "Sensor-fault stress (2020-21)")):
        if (OUT / fn).exists():
            tables += f"<h2>{cap}</h2>" + pd.read_csv(OUT / fn).round(3).to_html(index=False)
    html = ("<!doctype html><meta charset='utf-8'><title>Objective 3 - common plant</title>"
            "<style>body{font-family:system-ui,sans-serif;margin:24px;max-width:1200px}img{max-width:100%}"
            "table{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto}td,th{border:1px solid #ccc;padding:3px 7px}</style>"
            "<h1>Objective 3, Tamil Nadu, common plant (100 L, 2.0 m2, 175 L/day)</h1>"
            "<p>Action: collector flow only. Simulation only. Collector F_R does not depend on flow in this model, so part of "
            "the flow behaviour is a model artefact.</p>" + "".join(parts) + tables)
    (OUT / "dashboard.html").write_text(html, encoding="utf-8")
    print("dashboard ->", OUT / "dashboard.html")


if __name__ == "__main__":
    main()
