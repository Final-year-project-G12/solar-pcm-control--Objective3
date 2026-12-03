"""
Objective 3 portal, Tamil Nadu, common plant.   streamlit run o3c/portal.py

Replays one weather window through Objective 2's unchanged physics for four systems side by side: plain water tank,
PCM tank at constant flow, PCM tank with the tuned rule, PCM tank with the selected SAC controller.
Simulation only. Only train / validation years (2016-2021) can be replayed.
"""
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                                      # noqa: E402
import plotly.graph_objects as go                        # noqa: E402
import streamlit as st                                   # noqa: E402

from o3c import plant as P                               # noqa: E402
from o3c.controllers import Rule                         # noqa: E402
from o3c.numpy_policy import sac_controller              # noqa: E402

RES = ROOT / "results_o3c"
NAMES = {"plain": "Plain tank (no PCM)", "b0": "PCM, constant 0.030", "b1": "PCM, tuned rule", "sac": "PCM, SAC (AI)"}
COLOR = {"plain": "#b9a27a", "b0": "#7f7f7f", "b1": "#222222", "sac": "#eb6834"}
YEARS = (2016, 2017, 2018, 2019, 2020, 2021)
WARMUP_DAYS = 7


def controller(key: str, regime: int):
    if key in ("plain", "b0"):
        return P.FLOW_NOMINAL
    if key == "b1":
        b = json.loads((RES / "b1_selected.json").read_text())[str(regime)]
        return Rule(mode="guard", low=b["base"], high=0.010, t_thr=b["thr"])
    return sac_controller(regime)


@st.cache_data(show_spinner=False)
def replay(regime: int, year: int, first_day: int, days: int, key: str) -> pd.DataFrame:
    """Warm up for up to 7 days under the same controller, then record the window."""
    st_ = P.Stepper(regime, year, water_only=(key == "plain"))
    start = 24 * max(first_day - WARMUP_DAYS, 0)
    st_.reset(start)
    ctl = controller(key, regime)
    if hasattr(ctl, "reset"):
        ctl.reset()
    last, rows = None, []
    for i in range(start, min(24 * (first_day + days), st_.n)):
        flow = ctl if isinstance(ctl, float) else ctl.act(st_, last)
        last = st_.step(flow)
        if i >= 24 * first_day:
            rows.append({"hour": i - 24 * first_day, "clock": last["hod"], "flow": last["flow"],
                         "top_C": float(last["t_top"]), "delivered_kWh": float(last["edel_kWh"]),
                         "guard_h": float(last["shield_water_h"] + last["shield_pcm_h"]),
                         "over_limit_h": float(last["over_limit_h"]), "irradiance": float(st_.y["ghi"][i])})
    return pd.DataFrame(rows)


def line(runs, column, title, cumulative=False, keys=None):
    fig = go.Figure()
    for k in keys or NAMES:
        y = runs[k][column].cumsum() if cumulative else runs[k][column]
        fig.add_trace(go.Scatter(x=runs[k]["hour"], y=y, name=NAMES[k], line=dict(color=COLOR[k], shape="hv")))
    fig.update_layout(title=title, height=320, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2), xaxis_title="hours from start")
    return fig


def table(name: str, caption: str):
    f = RES / name
    if f.exists():
        st.subheader(caption)
        st.dataframe(pd.read_csv(f).round(3), hide_index=True)


st.set_page_config(page_title="O3 Tamil Nadu - PCM flow control", layout="wide")
st.title("Tamil Nadu - AI flow control of a PCM solar water heater")
st.caption("100 L tank, 2.0 m2 collector, 175 L/day at 45 C. The only thing controlled is the pump flow rate. "
           "Software simulation, not field validation.")

with st.sidebar:
    regime = st.selectbox("Climate regime", (0, 1, 2),
                          format_func=lambda r: f"Regime {r} ({P.design_of(r)['selected_pcm']})")
    year = st.selectbox("Weather year", YEARS, index=YEARS.index(2020))
    day = st.date_input("Start date", dt.date(2021, 4, 10), min_value=dt.date(2021, 1, 1), max_value=dt.date(2021, 12, 31),
                        help="Only month and day are used.")
    days = st.slider("Days", 1, 14, 4)
    if st.button("Run", type="primary"):
        st.session_state["window"] = (regime, year, min(day.timetuple().tm_yday - 1, 365 - days), days)

live, results = st.tabs(["Live Controller", "Results"])

with live:
    if "window" not in st.session_state:
        st.info("Choose a regime and a date on the left, then press Run.")
    else:
        r, y, first, n = st.session_state["window"]
        with st.spinner("Running the physics..."):
            runs = {k: replay(r, y, first, n, k) for k in NAMES}
        sums = {k: runs[k][["delivered_kWh", "guard_h", "over_limit_h"]].sum() for k in NAMES}
        a, b, c = st.columns(3)
        a.metric("Hot water delivered", f"{sums['sac'].delivered_kWh:.1f} kWh",
                 f"{sums['sac'].delivered_kWh - sums['plain'].delivered_kWh:+.1f} kWh vs plain tank")
        b.metric("Overheat-guard time", f"{sums['sac'].guard_h:.1f} h",
                 f"{sums['sac'].guard_h - sums['b0'].guard_h:+.1f} h vs constant flow", delta_color="inverse")
        c.metric("Time over a hard limit", f"{sums['sac'].over_limit_h:.2f} h")
        st.dataframe(pd.DataFrame([{"System": NAMES[k], "Delivered kWh": round(sums[k].delivered_kWh, 2),
                                    "Guard hours": round(sums[k].guard_h, 2),
                                    "Mean flow kg/s": round(runs[k].flow.mean(), 4)} for k in NAMES]), hide_index=True)
        st.plotly_chart(line(runs, "flow", "Pump flow chosen [kg/s]", keys=("b0", "b1", "sac")))
        st.plotly_chart(line(runs, "top_C", "Top-of-tank temperature [C] (water guard at 72)"))
        st.plotly_chart(line(runs, "delivered_kWh", "Cumulative energy delivered [kWh]", cumulative=True))
        st.plotly_chart(line(runs, "guard_h", "Cumulative overheat-guard hours", cumulative=True))
        with st.expander("Hour by hour (SAC)"):
            st.dataframe(runs["sac"].round(3), hide_index=True)

with results:
    st.markdown("**Final test, 2022-23 (pre-registered, run once).** SAC delivers more hot water than the plain tank in all "
                "three regimes but has **more** overheat-guard hours than the plain tank. Against the tuned rule it is better "
                "on both counts in regimes 0 and 2, and not in regime 1.")
    for name, cap in (("plain_tank", "Against the plain water tank"), ("final_years", "All controllers, 2022-23"),
                      ("validate", "Validation years 2020-21"), ("tradeoff_all_seeds", "All 45 training runs"),
                      ("learning_curves", "Learning curves"), ("behaviour_4days", "Behaviour over four days")):
        img = RES / "figures" / f"{name}.png"
        if img.exists():
            st.subheader(cap)
            st.image(str(img))
    table("plain_tank_comparison.csv", "Plain-tank comparison (post-hoc)")
    table("final_summary.csv", "Final years 2022-23")
    table("benchmark_summary.csv", "Benchmark over seeds")
    table("fault_stress.csv", "Sensor-fault stress, selected SAC")
