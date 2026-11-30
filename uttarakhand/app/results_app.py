"""
app/results_app.py -- results dashboard of the rebuilt Objective 3, Uttarakhand (100 L plant at 175 L/day).

    streamlit run app/results_app.py            (from the uttarakhand/ folder)

Read-only: it shows the result files under results/common100L_2a12f61b697e/ (the tables scripts/report.py writes, the L15
selection, the MATLAB gates and figures) and docs/FINDINGS_COMMON100L.md. Nothing is simulated here, and the test years are never
re-run. The interactive replay / live portal of the archived 50 L study is uttarakhand/legacy_50L/app/streamlit_app.py.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "common100L_2a12f61b697e"
REP = R / "report"

st.set_page_config(page_title="O3 Uttarakhand results", layout="wide")

BLUE, GREY = "#2a78d6", "#8a8984"        # reference palette slot 1; neutral for the B0 reference bar
REGIMES = {0: "Regime 0 (PCM, staggered)", 1: "Regime 1 (PCM, single layer)", 2: "Regime 2 (PCM, radial)",
           3: "Regime 3 (water only)"}
NAMES = {"B0": "B0 always charge (selected)", "B1": "B1 reactive rule", "B2": "B2 forecast rule", "B3": "B3 MPC",
         "exploreA1_DQN": "A1 DQN (exploratory)", "oracle_shield": "Near-oracle, shield", "oracle_del": "Near-oracle, delivery"}
ORDER = list(NAMES)


@st.cache_data(show_spinner=False)
def csv(rel):
    p = R / rel
    return pd.read_csv(p) if p.exists() else None


def text(p):
    return p.read_text(encoding="utf-8") if p.exists() else ""


def controller_table(df, k):
    g = df[df.regime == k].copy()
    g["name"] = g.controller.map(NAMES).fillna(g.controller)
    g["order"] = g.controller.map({c: i for i, c in enumerate(ORDER)}).fillna(99)
    g = g.sort_values("order")
    return pd.DataFrame({"Controller": g.name, "45 °C delivery (kWh/yr)": g.E_del_annual_kWh.round(0),
                         "vs B0 (%)": (100 * g.delivery_vs_B0).round(1), "Shield hours / yr": g.shield_h.round(1),
                         "Cut vs B0 (h/yr)": g.shield_cut_h.round(1), "Hygiene share of days": g.hyg_share_days.round(3),
                         "Hard-limit hours": g.hours_over_limit.round(2)}).reset_index(drop=True)


def bars(t, value, title, fmt):
    d = t.assign(ref=t.Controller.str.startswith("B0"))
    return (alt.Chart(d, title=title).mark_bar(cornerRadiusEnd=4, height=16)
            .encode(y=alt.Y("Controller:N", sort=None, title=None),
                    x=alt.X(f"{value}:Q", title=value),
                    color=alt.condition("datum.ref", alt.value(GREY), alt.value(BLUE)),
                    tooltip=["Controller", alt.Tooltip(f"{value}:Q", format=fmt)])
            .properties(height=36 * len(d) + 30))


# ------------------------------------------------------------------------------------------------ header
st.title("Objective 3 — Uttarakhand results (100 L plant at 175 L/day)")
lock = json.loads(text(R / "o3_test.lock") or "{}")
st.caption("Supervisory control of the collector loop (enable / bypass each hour) on the plant Objective 2 installed: 100 L tank, "
           "2.0 m² collector, 175 L/day, PCM in regimes 0-2, water only in regime 3. Simulator results from Objective 2's frozen "
           f"kernel, not field measurements. One-shot test run {lock.get('run_id', '-')}.")

test = csv("report/test_controllers.csv")
if test is None:
    st.warning("No test results yet (results/common100L_2a12f61b697e/report/test_controllers.csv).")
    st.stop()

b2 = test[test.controller == "B2"].set_index("regime")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Selected policy", "B0 in all 4 regimes", help="No DRL candidate cleared the pre-registered shield band (L15).")
c2.metric("B2 shield-hour cut, regimes 0-2", f"{100 * (b2.shield_cut_h / (b2.shield_h + b2.shield_cut_h)).loc[[0, 1, 2]].min():.0f}"
          f"-{100 * (b2.shield_cut_h / (b2.shield_h + b2.shield_cut_h)).loc[[0, 1, 2]].max():.0f} %",
          help="One-shot test 2006-2010, versus always charging.")
c3.metric("B2 delivery vs B0", f"{100 * b2.delivery_vs_B0.loc[[0, 1, 2]].min():.1f}-{100 * b2.delivery_vs_B0.loc[[0, 1, 2]].max():.1f} %")
stress = csv("report/stress_summary.csv")
hard = max(float(test.hours_over_limit.max()), float(stress.hours_over_limit.max()) if stress is not None else 0.0)
c4.metric("Hard-limit hours, every test and stress run", f"{hard:g}")

tabs = st.tabs(["One-shot test 2006-2010", "Validation & selection", "DRL training", "Robustness", "MATLAB checks", "Findings"])

# ------------------------------------------------------------------------------------------------ test
with tabs[0]:
    k = st.radio("Regime", list(REGIMES), format_func=REGIMES.get, horizontal=True, key="test_regime")
    t = controller_table(test, k)
    a, b = st.columns(2)
    a.altair_chart(bars(t, "Shield hours / yr", "Overheat-shield hours per year (fewer is better)", ".1f"), width="stretch")
    b.altair_chart(bars(t, "vs B0 (%)", "Annual 45 °C delivery, % of B0 (95 % rule)", ".1f")
                   + alt.Chart(pd.DataFrame({"x": [95]})).mark_rule(strokeDash=[4, 3], color="#52514e").encode(x="x:Q"),
                   width="stretch")
    st.dataframe(t, hide_index=True, width="stretch")
    st.caption("Fully solid start, mean of 2006-2010. Partly charged and fully liquid starts give the same annual cut to 0.1 h. "
               "The A1 DQN is the exploratory arm (larger shield weight, registered as addendum A1); it is reported apart and is "
               "never the selected policy.")
    py = csv("report/test_per_year.csv")
    if py is not None:
        with st.expander("Per test year"):
            p = py[py.regime == k].copy()
            p["controller"] = p.controller.map(NAMES).fillna(p.controller)
            st.dataframe(p.pivot(index="year", columns="controller", values="E_del_annual_kWh").round(0),
                         width="stretch")
            st.dataframe(p.pivot(index="year", columns="controller", values="shield_h").round(1), width="stretch")
    rep = csv("report/report_years_controllers.csv")
    if rep is not None:
        with st.expander("Report-only years 2024-2025 (project-exposed)"):
            st.dataframe(controller_table(rep, k), hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------------ validation / selection
with tabs[1]:
    sel = csv("l15/selection.csv")
    if sel is not None:
        s = sel.copy()
        s["arm"] = s.exploratory.map({True: "exploratory A1", False: "confirmatory"}) if "exploratory" in s else "confirmatory"
        st.subheader("L15 selection (validation 2020-2021)")
        st.dataframe(s[["regime", "cid", "arm", "n_accepted", "eligible", "median_cut_h", "cut_lo95", "cut_hi95", "band_shield_h",
                        "clears_band", "E_del_ratio_median"]].round(3).rename(columns={
                            "cid": "candidate", "n_accepted": "seeds accepted (of 5)", "median_cut_h": "median cut h/yr",
                            "cut_lo95": "median seed cut, 2.5 %", "cut_hi95": "97.5 %", "band_shield_h": "O3 band h",
                            "E_del_ratio_median": "median delivery vs B0"}), hide_index=True, width="stretch")
        st.caption("A candidate wins only if at least 3 of 5 seeds meet the acceptance rule and the median seed's 7-day block "
                   "bootstrap lower bound of the cut exceeds the O3 band. No confirmatory candidate does, so B0 stays the policy.")
    img = REP / "plots" / "validation_tradeoff.png"
    if img.exists():
        st.image(str(img), caption="Validation 2020-2021: delivery vs shield hours for every controller.")

# ------------------------------------------------------------------------------------------------ DRL training
with tabs[2]:
    st.markdown("**Why the pre-registered DRL learned B0.** Under the registered reward, always charging earns the highest return: "
                "delivery is counted three times, so a shield-hour cut is worth less than the delivery it costs.")
    rw = csv("l14/stage1_reward_check.csv")
    if rw is not None:
        st.dataframe(rw.round(1), hide_index=True, width="stretch")
    fv = csv("l14/forecast_value_dqn.csv")
    if fv is not None:
        st.markdown("**Forecast value** (DQN, seeds 0-2, training-time validation): the spread between seeds is larger than the "
                    "differences between forecast modes.")
        st.dataframe(fv.round(3), hide_index=True, width="stretch")
    ad = R / "l13" / "addendum_A1.json"
    if ad.exists():
        a1 = json.loads(ad.read_text())
        st.markdown("**Exploratory addendum A1**: " + a1["change"])
        st.dataframe(pd.DataFrame({k: {"registered λ": v["lam_registered"], "A1 λ": v["weights_override"]["lam"]}
                                   for k, v in a1["per_regime"].items()}).T.round(3), width="stretch")

# ------------------------------------------------------------------------------------------------ robustness
with tabs[3]:
    if stress is not None:
        k = st.radio("Regime", list(REGIMES), format_func=REGIMES.get, horizontal=True, key="stress_regime")
        s = stress[stress.regime == k]
        piv = s.pivot_table(index="case", columns="controller", values="shield_h").round(1)
        piv.columns = [NAMES.get(c, c) for c in piv.columns]
        st.markdown("**Shield hours per year under each stress case** (validation 2020-2021, deployed controllers).")
        st.dataframe(piv, width="stretch")
        dl = s.pivot_table(index="case", columns="controller", values="E_del_annual_kWh").round(0)
        dl.columns = [NAMES.get(c, c) for c in dl.columns]
        with st.expander("45 °C delivery (kWh/yr) under each stress case"):
            st.dataframe(dl, width="stretch")
        st.caption("A1's OOD guard (|z| > 6) hands every hour to B0 when mains temperature shifts or the forecast is lost: safe, "
                   "but its benefit is gone. A dead pyranometer returns every controller to B0 behaviour.")

# ------------------------------------------------------------------------------------------------ MATLAB
with tabs[4]:
    for name, folder in (("M2", "m2_matlab"), ("M3", "m3_matlab")):
        g = text(R / folder / f"{name.lower()}_gate.txt")
        st.markdown(f"**{name}**")
        st.code(g or "not run", language=None)
    figs = sorted((R / "m3_matlab" / "figures").glob("*.png")) + sorted((R / "m2_matlab" / "figures").glob("*.png"))
    if figs:
        f = st.selectbox("Figure", figs, format_func=lambda p: f"{p.parent.parent.name} / {p.stem}")
        st.image(str(f), width="stretch")

# ------------------------------------------------------------------------------------------------ findings
with tabs[5]:
    st.markdown(text(ROOT / "docs" / "FINDINGS_COMMON100L.md") or "docs/FINDINGS_COMMON100L.md not found.")
