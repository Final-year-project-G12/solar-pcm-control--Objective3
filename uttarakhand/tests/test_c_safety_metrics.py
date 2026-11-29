"""L10 / O3-2 / gate G5: no action sequence gets past the kernel shield; invalid actions are refused; faulty sensor readings
switch the controller to the B0 fail-safe; the O3 metrics (delivery, window delivery, shield hours, hygiene) equal O2's."""
import math

import numpy as np
import pytest

from o3c import bridge as br
from o3c import metrics, roles
from o3c.safety import (FAILSAFE_ACTION, InvalidActionError, Reading, SafeController, SensorMonitor, reading_from,
                        validate_action)
from o3c.stepper import BYPASS, ENABLE, HourlyStepper


# ---------------------------------------------------------------- actions
@pytest.mark.parametrize("a", [0, 1, np.int64(1), np.array([0]), np.array(1, dtype=np.int32)])
def test_valid_actions(a):
    assert validate_action(a) in (BYPASS, ENABLE)


@pytest.mark.parametrize("a", [2, -1, 0.5, 1.0, True, None, "ENABLE", float("nan"), np.array([0.3]), np.array([0, 1]),
                               0.03])
def test_invalid_actions_refused(a):
    with pytest.raises(InvalidActionError):
        validate_action(a)


# ---------------------------------------------------------------- the shield cannot be bypassed
def _patterns(n, hod):
    rng = np.random.default_rng(7)
    return {"always_enable": np.ones(n, int),
            "random": rng.integers(0, 2, n),
            # hold back the morning, then dump the whole afternoon into the tank: the hardest case for the guard
            "morning_bypass_burst": np.where(hod < 12, BYPASS, ENABLE),
            "chatter": np.arange(n) % 2}


@pytest.mark.parametrize("regime", [0, 1, 2, 3])
def test_no_action_sequence_passes_the_shield(regime):
    w = roles.load_weather(regime, 2019, "train")
    st0 = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], 150, initial_water_C=65.0, initial_pcm_state="liquid"), w)
    sc = br.load_config()["safety"]
    for name, acts in _patterns(len(w), st0.hod).items():
        st = st0.clone()
        s = metrics.summarize([st.step(int(a)) for a in acts])
        assert s["hours_over_limit"] == 0.0 and s["n_hard_violations"] == 0, name
        assert s["max_water_C"] <= sc["hard_water_C"], name
        if st.case.has_pcm:          # water-only tank: max_pcm_C is the water temperature (O2 convention)
            assert s["max_pcm_C"] <= sc["hard_pcm_C"], name


# ---------------------------------------------------------------- sensor monitor
def _r(**kw):
    base = dict(hour_index=10, GHI_Wm2=500.0, GHI_clearsky_Wm2=700.0, T_top_C=50.0, T_bottom_C=30.0, T_amb_C=15.0, age_h=0.0)
    return Reading(**{**base, **kw})


@pytest.mark.parametrize("kw,code", [({"GHI_Wm2": float("nan")}, "GHI_missing"), ({"GHI_Wm2": -5.0}, "GHI_negative"),
                                     ({"GHI_Wm2": 1100.0}, "GHI_above_clearsky"),
                                     ({"GHI_Wm2": 80.0, "GHI_clearsky_Wm2": 0.0}, "GHI_at_night"),
                                     ({"T_top_C": 120.0}, "T_top_out_of_range"), ({"T_bottom_C": None}, "T_bottom_missing"),
                                     ({"T_amb_C": 70.0}, "T_amb_out_of_range"), ({"age_h": 3.0}, "stale")])
def test_monitor_flags(kw, code):
    m = SensorMonitor()
    assert code in m.check(_r(**kw))
    assert m.events and code in m.events[-1]["faults"]


def test_monitor_flags_stuck_pyranometer():
    m = SensorMonitor()
    n = int(m.cfg["stuck_hours"])
    faults = [m.check(_r(hour_index=i, GHI_Wm2=432.1)) for i in range(n)]
    assert all(not f for f in faults[:-1]) and "GHI_stuck" in faults[-1]


def test_safe_controller_falls_back_to_b0_and_logs():
    ctl = SafeController(lambda obs: BYPASS)
    assert ctl.act(None, _r()) == BYPASS
    assert ctl.act(None, _r(GHI_Wm2=-1.0)) == FAILSAFE_ACTION == ENABLE
    assert ctl.n_failsafe == 1 and len(ctl.monitor.events) == 1
    with pytest.raises(InvalidActionError):
        SafeController(lambda obs: 0.7).act(None, _r())


@pytest.mark.parametrize("regime", [0, 3])
def test_monitor_quiet_on_clean_weather(regime):
    """No false alarms on a real (clean) NASA POWER year with the simulator's own tank temperatures."""
    w = roles.load_weather(regime, 2018, "train")
    st = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], 150), w)
    m = SensorMonitor()
    for t in range(len(w) - 1):
        row = st.step(ENABLE)
        m.check(reading_from(row, w.iloc[t + 1]))
    assert not m.events, m.events[:5]


# ---------------------------------------------------------------- metrics equal O2's
@pytest.mark.parametrize("regime", [1, 3])
def test_metrics_equal_o2(regime):
    from src.design.box import hygiene as o2_hygiene
    w = roles.load_weather(regime, 2017, "train")
    ref = br.run_case_for(regime, w, 150)
    st = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], 150), w)
    s = metrics.summarize([st.step(ENABLE) for _ in range(len(w))])
    t, m = ref["tes"], ref["metrics"]
    assert s["E_del_annual_kWh"] == pytest.approx(t["E_del45_annual_kWh"], rel=1e-9)
    assert s["E_del_window_kWh"] == pytest.approx(t["E_del45_window_kWh"], rel=1e-9)
    assert s["shield_h"] == pytest.approx(m["shield_water_h"] + m["shield_pcm_h"], rel=1e-9)
    h = o2_hygiene(ref["hourly"])
    assert (s["hyg_share_days"], s["hyg_longest_gap_days"]) == (h["hyg_share_days"], h["hyg_longest_gap_days"])
    assert 0.0 <= s["hyg_share_days"] <= 1.0 and s["n_switches"] == 0 and s["bypass_hours"] == 0
    assert math.isfinite(s["E_unmet_kWh"])
