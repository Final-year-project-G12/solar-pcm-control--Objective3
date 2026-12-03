"""
Stateful hourly stepper over Objective 2's UNCHANGED multi-node kernel.

How physics stays unchanged: the O2 setup code (run_case -> run_year_multinode) is run once
with the kernel temporarily wrapped to CAPTURE the arrays it builds; each step() then calls
the same compiled kernel on a one-hour window, carrying node temperatures and node PCM
enthalpies. Those two arrays are the kernel's whole persistent state, so hourly stepping is
numerically the annual run (tests/test_o3c.py checks it).

The only action is the collector flow rate (kernel parameter P[4]).
"""
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
O2 = ROOT.parent / "objective2_design_optimization"
if str(O2) not in sys.path:
    sys.path.insert(0, str(O2))

import src.simulation.tank_model_multinode as tm                      # noqa: E402
from src.design.space import geometry_bounds, load_space, to_design   # noqa: E402
from src.io_utils import load_system_config                           # noqa: E402
from src.metrics.tes_metrics import WINDOW_HOURS                      # noqa: E402
from src.simulation.run_case import run_case                          # noqa: E402
from src.simulation.tank_model import _demand_hour_of_day             # noqa: E402
from src.weather import roles                                         # noqa: E402
from src.weather.inventory import CURRENT_MEDOIDS                     # noqa: E402

STATE = "tamilnadu"
RESULT_DIR = O2 / "results" / "common100L_5e66ebc47a07"
CONTRACT_PATH = RESULT_DIR / "o3_environment_contract_tamilnadu.json"
ANCHORS = ("bottom", "center", "top")
DT_SEARCH, DT_CONFIRM = 150.0, 37.5
FLOW_MIN, FLOW_MAX, FLOW_NOMINAL = 0.010, 0.050, 0.030
# year roles allowed to Objective 3 (everything else is refused here, on top of O2's own guard)
O3_PURPOSE = {2016: "explore", 2017: "explore", 2018: "explore", 2019: "explore",
              2020: "select", 2021: "select", 2022: "report", 2023: "report"}
TRAIN_YEARS, VALIDATE_YEARS, FINAL_YEARS = (2016, 2017, 2018, 2019), (2020, 2021), (2022, 2023)
PREREG = ROOT / "results_o3c" / "preregistration.json"


@lru_cache(maxsize=1)
def contract() -> dict:
    c = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    sha = (RESULT_DIR / "o3_environment_contract_tamilnadu.sha256").read_text().split()[0]
    got = hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest()
    if got != sha:
        raise RuntimeError("environment contract hash mismatch: refusing to run")
    if roles.hardware_hash() != c["immutable_result_record"]["hardware_hash"]:
        raise RuntimeError("hardware hash differs from the contract: refusing to run")
    return c


def design_of(regime: int) -> dict:
    return next(d for d in contract()["static_design_per_regime"] if d["regime_id"] == regime)


@lru_cache(maxsize=None)
def weather(regime: int, year: int):
    if year not in O3_PURPOSE:
        raise PermissionError(f"year {year} is forbidden for Objective 3")
    if year in FINAL_YEARS and not PREREG.exists():
        raise PermissionError(f"{year} is a final-report year: write the pre-registration first")
    return roles.load_point_year(STATE, regime, CURRENT_MEDOIDS[regime], year, O3_PURPOSE[year])


@lru_cache(maxsize=None)
def _setup(regime: int, water_only: bool, anchor: str, dt: float) -> dict:
    """Capture the kernel arrays that O2's own setup code builds for this design."""
    d = design_of(regime)
    dv = to_design(d["capsule_inner_radius_m"], 0.40, FLOW_NOMINAL, d["arrangement"])
    assert dv.n_capsule == d["n_capsules"]
    sp = load_space()
    got = {}
    real = tm._kernel

    def spy(*a):
        got["a"] = a
        return real(*a)

    tm._kernel = spy
    try:
        run_case(STATE, regime, None if water_only else d["selected_pcm"], dv, design_bounds=geometry_bounds(),
                 weather=weather(regime, 2016).iloc[:24], tank_model=sp["model"]["tank_model"],
                 n_nodes=sp["model"]["n_nodes"], stack_anchor=anchor,
                 system_config_overrides={"solver": {"timestep_s": float(dt)}})
    finally:
        tm._kernel = real
    _, _, _, _, _, _, demand24, m_w, n_caps, loss_ua, P, T0, h0, _ = got["a"]
    return {"demand24": demand24.copy(), "m_w": m_w.copy(), "n_caps": n_caps.copy(), "loss_ua": loss_ua.copy(),
            "P": P.copy(), "T0": T0.copy(), "h0": h0.copy()}


@lru_cache(maxsize=None)
def year_arrays(regime: int, year: int) -> dict:
    w = weather(regime, year)
    a, b, circ = tm._collector_arrays(w, load_system_config())
    hod = w["local_hour"].to_numpy(dtype=np.int64)          # O2 indexes demand by local_hour
    assert int(hod[7]) == _demand_hour_of_day(w.iloc[7], 7)
    return {"tamb": w["T_amb_C"].to_numpy(dtype=float), "ghi": w["GHI_Wm2"].to_numpy(dtype=float),
            "clear": w["GHI_clearsky_Wm2"].to_numpy(dtype=float), "a": a, "b": b, "circ": circ, "hod": hod,
            "doy": np.arange(len(w)) // 24}


class Stepper:
    """One tank, one weather year, one action per hour."""

    def __init__(self, regime: int, year: int, water_only=False, anchor="center", dt=DT_SEARCH):
        s = _setup(regime, water_only, anchor, dt)
        self.s, self.y = s, year_arrays(regime, year)
        self.regime, self.water_only = regime, water_only
        self.P = s["P"].copy()
        self.n = len(self.y["tamb"])
        self.reset()

    def reset(self, start_hour: int = 0, T0=None, h0=None):
        self.i = int(start_hour)
        self.T = (self.s["T0"] if T0 is None else np.asarray(T0, float)).copy()
        self.h = (self.s["h0"] if h0 is None else np.asarray(h0, float)).copy()
        return self

    def step(self, flow: float) -> dict:
        """Advance one hour at `flow` [kg/s]. Out-of-envelope commands are refused, not silently used."""
        if not (FLOW_MIN - 1e-12 <= flow <= FLOW_MAX + 1e-12):
            raise ValueError(f"flow {flow} outside the contract envelope [{FLOW_MIN}, {FLOW_MAX}]")
        s, y, i = self.s, self.y, self.i
        self.P[4] = float(flow)
        j = i + 1
        hr, node_T, node_h, sc = tm._kernel(np.zeros(1), y["tamb"][i:j], y["hod"][i:j], y["a"][i:j], y["b"][i:j],
                                            y["circ"][i:j], s["demand24"], s["m_w"], s["n_caps"], s["loss_ua"],
                                            self.P, self.T, self.h, 1.0)
        self.T, self.h = node_T[0].copy(), node_h[0].copy()
        self.i = j
        hod = int(y["hod"][i])
        r = hr[0]
        return {"hour": i, "hod": hod, "flow": float(flow),
                "edel_kWh": r[11] / 1000.0, "in_window": hod in WINDOW_HOURS,
                "unmet_kWh": r[8] / 1000.0, "load_kWh": r[5] / 1000.0, "collector_kWh": r[4] / 1000.0,
                "shield_water_h": sc[26] / 3600.0, "shield_pcm_h": sc[27] / 3600.0,
                "over_limit_h": sc[28] / 3600.0, "t_top": r[0], "t_bottom": r[19], "t_pcm": r[2], "f_melt": r[3],
                "t_water_max": sc[9], "t_pcm_max": sc[10] if not self.water_only else float("nan"),
                "residual_J": (sc[0] + sc[7]) - (sc[2] + sc[3] + sc[8]), "q_coll_J": sc[0]}


class Totals:
    """Annual accumulator with the same definitions O2 uses."""

    def __init__(self):
        self.d = dict(g_window=0.0, g_annual=0.0, unmet=0.0, shield_water_h=0.0, shield_pcm_h=0.0,
                      over_limit_h=0.0, t_water_max=0.0, t_pcm_max=0.0, hours=0, residual_J=0.0, q_coll_J=0.0,
                      flow_sum=0.0)

    def add(self, o: dict):
        d = self.d
        d["g_annual"] += o["edel_kWh"]
        if o["in_window"]:
            d["g_window"] += o["edel_kWh"]
        d["unmet"] += o["unmet_kWh"]
        for k in ("shield_water_h", "shield_pcm_h", "over_limit_h", "residual_J", "q_coll_J"):
            d[k] += o[k]
        d["t_water_max"] = max(d["t_water_max"], o["t_water_max"])
        if o["t_pcm_max"] == o["t_pcm_max"]:
            d["t_pcm_max"] = max(d["t_pcm_max"], o["t_pcm_max"])
        d["flow_sum"] += o["flow"]
        d["hours"] += 1

    def result(self) -> dict:
        d = dict(self.d)
        d["mean_flow"] = d.pop("flow_sum") / max(d["hours"], 1)
        d["shield_h"] = d["shield_water_h"] + d["shield_pcm_h"]
        d["residual_pct"] = abs(d.pop("residual_J")) / max(d.pop("q_coll_J"), 1.0) * 100.0
        return d


def run_year(regime, year, controller, water_only=False, anchor="center", dt=DT_SEARCH) -> dict:
    """controller: float (constant flow) or object with .reset() and .act(stepper, last_obs) -> flow."""
    st = Stepper(regime, year, water_only, anchor, dt)
    tot, last = Totals(), None
    if hasattr(controller, "reset"):
        controller.reset()
    for _ in range(st.n):
        flow = controller if isinstance(controller, float) else controller.act(st, last)
        last = st.step(flow)
        tot.add(last)
    return tot.result()


def paired_gain(regime, year, controller, anchor, dt, twin_cache={}) -> dict:
    """PCM tank under `controller` minus the water-only twin at the NOMINAL 0.030 kg/s (the O2 baseline)."""
    key = (regime, year, dt)
    if key not in twin_cache:
        twin_cache[key] = run_year(regime, year, FLOW_NOMINAL, water_only=True, anchor="center", dt=dt)
    p, t = run_year(regime, year, controller, anchor=anchor, dt=dt), twin_cache[key]
    return {"regime": regime, "year": year, "anchor": anchor, "dt": dt,
            "gain_window": p["g_window"] - t["g_window"], "gain_annual": p["g_annual"] - t["g_annual"],
            "d_overheat": p["shield_h"] - t["shield_water_h"], **{f"pcm_{k}": v for k, v in p.items()},
            "twin_g_window": t["g_window"], "twin_g_annual": t["g_annual"], "twin_shield_h": t["shield_water_h"]}
