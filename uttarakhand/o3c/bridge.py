"""
o3c/bridge.py
=============
The ONE place where Objective 3 touches the rebuilt Objective 2 Uttarakhand code (100 L / 2.0 m2 plant at 175 L/day).

* Puts `o2_frozen/` (byte-exact snapshot of Objective---2/objective2-uttarakhand at commit 6f86781, branch
  uttarakhand-o2-175L, see o2_frozen/O2_SNAPSHOT.json) first on sys.path, so `src.*` and `config` resolve to O2's own modules.
* verify_contract(): the contract's own SHA-256 is pinned here; every provenance hash in the contract is re-checked against
  the snapshot; the installed design of every regime must agree with O2's frozen selection record (g10_selection_r*.json)
  and with what the O3 config expects (PCM in regimes 0-2, water-only in regime 3); the plant hash, the 45 C target, the
  fixed flow, the 100 L tank, the 175 L/day demand and the time steps must agree with the O3 config and O2's configs.
  Nothing runs if a check fails (plan O3-0: fail closed).
* run_case_for(): O2's run_case on the installed design of the regime, exactly as O2's src/optimize/evaluate.py calls it
  (multinode, 10 nodes, stack anchor; the water-only tank as O2's baseline.simulate_plain: pcm None, placeholder capsule
  vector), plus the O3 overrides (time step, initial water temperature, initial PCM state, delivery target for the 50 C
  secondary, collector and mains perturbations for L13). `water_only=True` gives the same-flow water-only twin.
* build_kernel_case(): runs that on a ONE-hour frame and captures the compiled kernel's arguments, so nothing in O2's setup
  is re-derived here.

No file under o2_frozen/ is modified.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

C_ROOT = Path(__file__).resolve().parents[1]
O2_ROOT = C_ROOT / "o2_frozen"
CONTRACT_PATH = O2_ROOT / "results" / "obj3_environment_contract_uttarakhand_100L_d175.json"
CONTRACT_SHA256 = "b1fee996739ea19082bf5114ce790dbb96f3a0325162709d9cb10cdf89780e5b"
CONFIG_PATH = C_ROOT / "configs" / "o3c_config.yaml"
STATE = "uttarakhand"
FLOW_KG_S = 0.03
PLACEHOLDER = (0.02, 0.05, "staggered")       # O2 baseline.simulate_plain: ignored when pcm is None (no capsules)
INITIAL_PCM_STATES = ("solid", "mid", "liquid")   # contract reset_scenarios: fully_solid / partially_charged / fully_liquid
ANCHORS = ("bottom", "center", "top")          # O2 robust anchors; "center" is O2's single-anchor default (D9)

if str(O2_ROOT) not in sys.path:
    sys.path.insert(0, str(O2_ROOT))

import src.simulation.tank_model_multinode as _tmm                     # noqa: E402
from src.design.space import geometry_bounds, load_space, to_design    # noqa: E402
from src.io_utils import get_regime, load_system_config                # noqa: E402
from src.simulation.run_case import run_case                           # noqa: E402

# contract provenance key -> snapshot path
_PROVENANCE_PATHS = {"configs/system_config_shared.yaml": "configs/system_config_shared.yaml",
                     "configs/design_space.yaml": "configs/design_space.yaml",
                     "configs/states/uttarakhand.yaml": "configs/states/uttarakhand.yaml",
                     "wp6_band.csv": "results/wp6_band.csv", "o2_test_2006_2010.csv": "results/o2_test_2006_2010.csv",
                     "test_lock": "results/locks/o2_test_2a12f61b697e.lock",
                     "o1_manifest_uttarakhand.json": "results/o1_manifest_uttarakhand.json",
                     **{f"g10_selection_r{k}.json": f"results/g10_selection_r{k}.json" for k in range(4)}}


class ContractError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def config_hash() -> str:
    return sha256_file(CONFIG_PATH)


@lru_cache(maxsize=1)
def load_contract() -> dict:
    with open(CONTRACT_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _selection(regime: int) -> dict:
    with open(O2_ROOT / "results" / f"g10_selection_r{regime}.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=None)
def installed_design(regime: int) -> dict:
    """The installed design of a regime from the contract: {'pcm': name or None, 'R_in_m', 'fraction', 'N', 'arrangement'}."""
    d = next(x for x in load_contract()["static_design_per_regime"] if x["regime_id"] == regime)["installed_design"]
    if d["type"] == "water_only_tank":
        return {"pcm": None, "R_in_m": None, "fraction": None, "N": 0, "arrangement": None}
    return {"pcm": d["pcm"], "R_in_m": float(d["capsule_inner_radius_m"]), "fraction": float(d["pcm_volume_fraction"]),
            "N": int(d["n_capsules"]), "arrangement": d["arrangement"]}


def verify_contract() -> dict:
    """Raise ContractError unless the contract and every input it fingerprints are unchanged."""
    checks = {"contract_sha256": sha256_file(CONTRACT_PATH) == CONTRACT_SHA256}
    c = load_contract()
    for key, h in c["provenance"].items():
        rel = _PROVENANCE_PATHS.get(key)
        checks[f"provenance:{key}"] = rel is not None and (O2_ROOT / rel).exists() and sha256_file(O2_ROOT / rel) == h
    cfg = load_config()
    checks["plant_hash"] = c["o2_confirmatory_test"]["plant_hash"] == cfg["plant_hash"]
    for d in c["static_design_per_regime"]:
        k = d["regime_id"]
        want = cfg["installed"][k]
        inst = installed_design(k)
        checks[f"installed:r{k}"] = (d["recommendation"] == ("pcm" if want == "pcm" else "water_only")
                                     and (inst["pcm"] is not None) == (want == "pcm"))
        sel = _selection(k)
        if inst["pcm"] is not None:          # contract design == O2's frozen pick, and to_design gives the same capsule count
            ch = sel["chosen"]
            checks[f"selection:r{k}"] = (sel["recommendation"] == "pcm" and ch["pcm"] == inst["pcm"]
                                         and ch["arrangement"] == inst["arrangement"] and ch["N"] == inst["N"]
                                         and abs(ch["R_in_m"] - inst["R_in_m"]) < 1e-12
                                         and abs(ch["fraction"] - inst["fraction"]) < 1e-12
                                         and abs(ch["flow"] - FLOW_KG_S) < 1e-12
                                         and to_design(inst["R_in_m"], inst["fraction"], FLOW_KG_S,
                                                       inst["arrangement"]).n_capsule == inst["N"])
        else:
            checks[f"selection:r{k}"] = sel["recommendation"] != "pcm"
    sysc = load_system_config()
    checks["target_45C"] = (c["global_limits"]["delivery_target_temp_C"] == sysc["delivery"]["target_temp_C"]
                            == cfg["service"]["primary_C"])
    checks["flow_fixed"] = abs(c["global_limits"]["flow_fixed_kg_s"] - FLOW_KG_S) < 1e-12
    checks["tank_100L"] = c["fixed_system"]["tank_volume_L"] == sysc["tank"]["volume_L"] == 100.0
    checks["demand_175L_day"] = (float(c["fixed_system"]["demand_daily_total_L"]) == float(cfg["demand"]["daily_total_L"])
                                 == 175.0)
    checks["report_dt"] = (float(c["time_step_s"]["report_and_test"]) == float(load_space()["model"]["report_timestep_s"])
                           == float(cfg["time_step_s"]["select_and_test"]))
    checks["train_dt"] = float(c["time_step_s"]["search"]) == float(cfg["time_step_s"]["train"])
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ContractError(f"contract / O2 snapshot check failed: {bad}")
    return checks


def mains_C(regime: int) -> float:
    return float(get_regime(STATE, regime)["T_mains_est_C"])


def overrides_for(dt_s: float, initial_water_C: float | None = None, target_C: float | None = None,
                  fr_tau_alpha_factor: float = 1.0, initial_pcm_state: str | None = None) -> dict:
    ov = {"solver": {"timestep_s": float(dt_s)}}
    if initial_water_C is not None:
        ov["solver"]["initial_water_temp_C"] = float(initial_water_C)
    if initial_pcm_state is not None:
        if initial_pcm_state not in INITIAL_PCM_STATES:
            raise ValueError(f"initial_pcm_state must be one of {INITIAL_PCM_STATES}")
        ov["solver"]["initial_pcm_state"] = initial_pcm_state
    if target_C is not None:
        ov["delivery"] = {"target_temp_C": float(target_C)}
    if fr_tau_alpha_factor != 1.0:
        ov["collector"] = {"fr_tau_alpha": float(load_system_config()["collector"]["fr_tau_alpha"]) * fr_tau_alpha_factor}
    return ov


def run_case_for(regime: int, weather, dt_s: float, initial_water_C: float | None = None, target_C: float | None = None,
                 fr_tau_alpha_factor: float = 1.0, mains_override_C: float | None = None, record_hourly: bool = True,
                 night_day_stride: int = 0, volume_multiplier: float = 1.0, timing_shift_hours: float = 0.0,
                 initial_pcm_state: str | None = None, stack_anchor: str = "center", water_only: bool = False,
                 n_nodes: int = 10):
    """O2's run_case on the regime's installed design (or its same-flow water-only twin), called like O2's evaluate_design /
    simulate_plain, plus the O3 overrides."""
    if stack_anchor not in ANCHORS:
        raise ValueError(f"stack_anchor must be one of {ANCHORS}")
    inst = installed_design(regime)
    if inst["pcm"] is None:
        pcm, (r, f, arr) = None, PLACEHOLDER
    else:
        pcm = None if water_only else inst["pcm"]      # twin: same design vector, pcm None (as O2's evaluate_night)
        r, f, arr = inst["R_in_m"], inst["fraction"], inst["arrangement"]
    return run_case(STATE, regime, pcm, to_design(r, f, FLOW_KG_S, arr), design_bounds=geometry_bounds(),
                    weather=weather, tank_model="multinode", n_nodes=int(n_nodes), stack_anchor=stack_anchor,
                    compute_tes_metrics=record_hourly, night_day_stride=night_day_stride, record_hourly=record_hourly,
                    system_config_overrides=overrides_for(dt_s, initial_water_C, target_C, fr_tau_alpha_factor,
                                                          initial_pcm_state),
                    mains_temp_override_C=mains_override_C, volume_multiplier=volume_multiplier,
                    timing_shift_hours=timing_shift_hours)


@dataclass
class KernelCase:
    """Everything the compiled O2 kernel needs, captured from O2's own setup path."""
    regime: int
    dt_s: float
    pcm: str | None
    m_w: np.ndarray
    n_caps: np.ndarray
    loss_ua: np.ndarray
    P: np.ndarray
    T0: np.ndarray
    h0: np.ndarray
    demand24: np.ndarray
    system_config: dict

    @property
    def mains_C(self) -> float:
        return float(self.P[2])

    @property
    def has_pcm(self) -> bool:
        return bool(self.n_caps.sum() > 0)

    @property
    def pcm_solidus_C(self) -> float:
        return float(self.P[8])

    @property
    def pcm_liquidus_C(self) -> float:
        return float(self.P[9])

    @property
    def target_C(self) -> float:
        return float(self.P[3])

    def with_target(self, target_C: float) -> "KernelCase":
        """Same physics, other delivery target (the target enters only the kernel's accounting: P[3])."""
        k = copy.copy(self)
        k.P = self.P.copy()
        k.P[3] = float(target_C)
        return k


def build_kernel_case(regime: int, weather_one_hour, dt_s: float, initial_water_C: float | None = None,
                      target_C: float | None = None, fr_tau_alpha_factor: float = 1.0,
                      mains_override_C: float | None = None, initial_pcm_state: str | None = None,
                      stack_anchor: str = "center", water_only: bool = False, n_nodes: int = 10) -> KernelCase:
    """Run O2's run_case on a ONE-hour frame and capture the compiled kernel's arguments."""
    cap = {}
    orig_k, orig_c = _tmm._kernel, _tmm._collector_arrays

    def k(*args):
        cap["args"] = args
        return orig_k(*args)

    def c(weather, cfg):
        cap["cfg"] = cfg
        return orig_c(weather, cfg)

    _tmm._kernel, _tmm._collector_arrays = k, c
    try:
        out = run_case_for(regime, weather_one_hour, dt_s, initial_water_C, target_C, fr_tau_alpha_factor,
                           mains_override_C, record_hourly=False, initial_pcm_state=initial_pcm_state,
                           stack_anchor=stack_anchor, water_only=water_only, n_nodes=n_nodes)
    finally:
        _tmm._kernel, _tmm._collector_arrays = orig_k, orig_c
    if not out["valid"]:
        raise ContractError(f"regime {regime}: installed design rejected by O2 geometry: {out['reason']}")
    (_g, _tamb, _hod, _a, _b, _circ, demand24, m_w, n_caps, loss_ua, P, T0, h0, _use) = cap["args"]
    inst = installed_design(regime)
    pcm = None if water_only else inst["pcm"]
    if int(round(n_caps.sum())) != (0 if pcm is None else inst["N"]):
        raise ContractError(f"regime {regime}: kernel has {n_caps.sum()} capsules, installed design has {inst['N']}")
    if abs(P[5] - float(dt_s)) > 1e-12:
        raise ContractError(f"kernel dt {P[5]} != requested {dt_s}")
    return KernelCase(regime=regime, dt_s=float(dt_s), pcm=pcm, m_w=m_w.copy(), n_caps=n_caps.copy(),
                      loss_ua=loss_ua.copy(), P=P.copy(), T0=T0.copy(), h0=h0.copy(), demand24=demand24.copy(),
                      system_config=cap["cfg"])


def kernel():
    """The compiled O2 kernel itself (never a copy)."""
    return _tmm._kernel


def collector_arrays(weather, cfg):
    return _tmm._collector_arrays(weather, cfg)


def hour_of_day_array(weather) -> np.ndarray:
    """Local clock hour per row, through O2's own _demand_hour_of_day (refuses a UTC-only frame)."""
    return np.array([_tmm._demand_hour_of_day(weather.iloc[i], i) for i in range(len(weather))], dtype=np.int64)
