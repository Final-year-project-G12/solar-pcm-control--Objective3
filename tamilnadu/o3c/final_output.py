"""
Group the finished results per regime into final_output/.   python -m o3c.final_output

Only filters and copies files already in results_o3c/. Nothing is simulated and no number is changed.
The hand-written files in final_output/ (the report, the handoff, the progress log) are not touched.
"""
import json
import shutil

import pandas as pd

from o3c import plant as P

RES = P.ROOT / "results_o3c"
OUT = P.ROOT / "final_output"
TABLES = {"final_2022_23.csv": "final_summary.csv",
          "final_2022_23_by_year_and_anchor.csv": "final_raw.csv",
          "validate_2020_21.csv": "validate_confirm_summary.csv",
          "plain_tank.csv": "plain_tank_comparison.csv",
          "sensor_faults.csv": "fault_stress.csv",
          "all_seeds.csv": "benchmark_all_runs.csv",
          "forecast_error.csv": "forecast_error.csv",
          "forecast_effect.csv": "forecast_effect.csv"}


def readme(r: int, pick: dict, b1: dict, pcm: str) -> str:
    final = pd.read_csv(RES / "final_summary.csv")
    final = final[final.regime == r].set_index("controller")
    plain = pd.read_csv(RES / "plain_tank_comparison.csv")
    plain = plain[(plain.period == "final 2022-23") & (plain.regime == r)].set_index("controller")
    rows = "\n".join(f"| {c} | {x.delivered_kWh:.0f} | {x.shield_h:.0f} | {x.over_limit_h:.0f} |"
                     for c, x in final.iterrows())
    verdict = "beats" if bool(final.loc["SAC", "beats_B1"]) else "does NOT beat"
    return f"""# Regime {r} ({pcm})

Written by `python -m o3c.final_output` from `results_o3c/`. Simulation only.

## Final test 2022-23, mean per year

| Controller | Delivered kWh | Overheat-guard h | Over-limit h |
|---|---|---|---|
{rows}

SAC **{verdict}** the tuned rule B1 (delivery at least equal and guard hours at most equal).
SAC minus the plain water tank: {plain.loc['SAC', 'delivered_minus_plain_kWh']:+.0f} kWh and {plain.loc['SAC', 'guard_h_minus_plain']:+.0f} guard hours.

## Controller
- SAC policy: `sac_policy.npz` (source model `results_o3c/{pick['path']}`).
- Fallback B1: flow {b1['base']:.3f} kg/s, switching to 0.010 at top-node {b1['thr']:.0f} C.

## Files
{chr(10).join(f'- `{name}` (rows of `results_o3c/{src}`)' for name, src in TABLES.items())}
"""


def main():
    picks = json.loads((RES / "preregistration.json").read_text())["picks"]
    b1 = json.loads((RES / "b1_selected.json").read_text())
    for r in (0, 1, 2):
        d = OUT / f"regime{r}"
        d.mkdir(parents=True, exist_ok=True)
        for name, src in TABLES.items():
            df = pd.read_csv(RES / src, dtype=str)          # text, so every value is copied exactly
            df[df.regime == str(r)].to_csv(d / name, index=False)
        shutil.copy2(RES / "deploy" / f"sac_r{r}.npz", d / "sac_policy.npz")
        (d / "README.md").write_text(readme(r, picks[f"sac_r{r}"], b1[str(r)], P.design_of(r)["selected_pcm"]),
                                     encoding="utf-8")
    shutil.copytree(RES / "figures", OUT / "reports" / "figures", dirs_exist_ok=True)
    shutil.copy2(RES / "dashboard.html", OUT / "reports" / "dashboard.html")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
