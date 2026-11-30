"""
o3c/safety.py
=============
L10 / O3-2 (plan 8.4): the controller-side safety layer. The kernel shield (water 72 / 75 C, PCM 62 / 65 C) is and stays the ONLY
actuator override: nothing here can switch the collector loop on against it, and nothing here weakens it.

* validate_action(): the only actions are BYPASS (0) and ENABLE (1); anything else (a float, 2, NaN, a flow value) is refused
  before it reaches the stepper.
* SensorMonitor: plausibility and staleness checks on the readings a real controller would see (GHI against the stored NASA
  clear-sky GHI, the tank and ambient thermocouples, reading age). A faulty reading is FLAGGED; the policy's action is then
  replaced by the fail-safe B0 action (ENABLE: the plant's own behaviour under the shield) and the event is logged.
* SafeController: wraps any policy `act(obs) -> action` with the validator and the monitor.

Thresholds are O3 choices from configs/o3c_config.yaml (safety.monitor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from o3c import bridge as br
from o3c.stepper import BYPASS, ENABLE

FAILSAFE_ACTION = ENABLE          # B0: always enable; the kernel shield still protects the tank


class InvalidActionError(ValueError):
    pass


def validate_action(action) -> int:
    """Return the action as int 0/1, or raise InvalidActionError. Only integers are accepted (Python int or a numpy integer,
    also as a size-1 array as Stable-Baselines3 returns it); bools, floats and anything else are refused."""
    if isinstance(action, np.ndarray) and action.size == 1:
        action = action.reshape(()).item() if np.issubdtype(action.dtype, np.integer) else action
    if isinstance(action, np.integer):
        action = int(action)
    if isinstance(action, bool) or not isinstance(action, int) or action not in (BYPASS, ENABLE):
        raise InvalidActionError(f"action must be BYPASS (0) or ENABLE (1), got {action!r}")
    return action


@dataclass
class Reading:
    """What the controller sees in one hour (sensor values, not the simulator's truth)."""
    hour_index: int
    GHI_Wm2: float
    GHI_clearsky_Wm2: float
    T_top_C: float
    T_bottom_C: float
    T_amb_C: float
    age_h: float = 0.0


@dataclass
class SensorMonitor:
    cfg: dict = field(default_factory=lambda: br.load_config()["safety"]["monitor"])
    _ghi_hist: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def check(self, r: Reading) -> list[str]:
        """Return the list of fault codes for this reading (empty list: plausible). Every fault is logged in `events`."""
        c = self.cfg
        faults = []
        vals = {"GHI": r.GHI_Wm2, "T_top": r.T_top_C, "T_bottom": r.T_bottom_C, "T_amb": r.T_amb_C}
        for k, v in vals.items():
            if v is None or not math.isfinite(float(v)):
                faults.append(f"{k}_missing")
        if "GHI_missing" not in faults:
            g = float(r.GHI_Wm2)
            if g < 0.0:
                faults.append("GHI_negative")
            cs = float(r.GHI_clearsky_Wm2)
            if cs <= 0.0 and g > c["ghi_night_max_Wm2"]:
                faults.append("GHI_at_night")
            elif g > c["ghi_max_over_clearsky_factor"] * cs + c["ghi_margin_Wm2"]:
                faults.append("GHI_above_clearsky")
            if cs > 0.0:
                self._ghi_hist.append(g)
                self._ghi_hist = self._ghi_hist[-int(c["stuck_hours"]):]
                if len(self._ghi_hist) == int(c["stuck_hours"]) and len(set(self._ghi_hist)) == 1:
                    faults.append("GHI_stuck")
        lo, hi = c["t_water_range_C"]
        for k in ("T_top", "T_bottom"):
            if f"{k}_missing" not in faults and not lo <= float(vals[k]) <= hi:
                faults.append(f"{k}_out_of_range")
        lo, hi = c["t_amb_range_C"]
        if "T_amb_missing" not in faults and not lo <= float(r.T_amb_C) <= hi:
            faults.append("T_amb_out_of_range")
        if r.age_h > c["max_age_h"]:
            faults.append("stale")
        if faults:
            self.events.append({"hour_index": r.hour_index, "faults": faults})
        return faults


class SafeController:
    """policy -> validated action; on any sensor fault the fail-safe B0 action is used and the event logged."""

    def __init__(self, policy, monitor: SensorMonitor | None = None):
        self.policy = policy
        self.monitor = monitor or SensorMonitor()
        self.n_failsafe = 0

    def act(self, obs, reading: Reading) -> int:
        if self.monitor.check(reading):
            self.n_failsafe += 1
            return FAILSAFE_ACTION
        return validate_action(self.policy(obs))


def reading_from(step_row: dict, weather_row, age_h: float = 0.0) -> Reading:
    """Sensor reading for the NEXT decision, built from the stepper's last record and the hour's weather."""
    return Reading(hour_index=int(step_row["hour_index"]) + 1, GHI_Wm2=float(weather_row["GHI_Wm2"]),
                   GHI_clearsky_Wm2=float(weather_row["GHI_clearsky_Wm2"]), T_top_C=float(step_row["T_top"]),
                   T_bottom_C=float(step_row["T_bottom"]), T_amb_C=float(weather_row["T_amb_C"]), age_h=age_h)
