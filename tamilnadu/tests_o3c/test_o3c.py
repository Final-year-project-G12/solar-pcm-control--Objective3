"""The contract's acceptance_test_before_drl_training, for the flow-only action. python -m pytest tests_o3c -q"""
import numpy as np
import pytest

from o3c import plant as P


def _run(regime=0, year=2016, hours=240, flows=None, **kw):
    st = P.Stepper(regime, year, **kw)
    flows = flows if flows is not None else [0.030] * hours
    return [st.step(f) for f in flows]


def test_contract_loads_and_hashes_match():
    assert P.contract()["static_design_per_regime"][0]["n_capsules"] == 140


@pytest.mark.parametrize("regime", [0, 1, 2])
def test_stepper_equals_annual_kernel(regime):
    from src.design.space import geometry_bounds, to_design
    from src.simulation.run_case import run_case
    d = P.design_of(regime)
    dv = to_design(d["capsule_inner_radius_m"], 0.40, 0.030, d["arrangement"])
    w = P.weather(regime, 2016).iloc[:24 * 120]
    ref = run_case(P.STATE, regime, d["selected_pcm"], dv, design_bounds=geometry_bounds(), weather=w,
                   tank_model="multinode", n_nodes=10, stack_anchor="center",
                   system_config_overrides={"solver": {"timestep_s": 150.0}})
    out = _run(regime, 2016, hours=len(w))
    assert abs(sum(o["edel_kWh"] for o in out) - ref["hourly"]["Edel_target_Wh"].sum() / 1000.0) < 1e-9
    assert abs(sum(o["shield_water_h"] for o in out) - ref["metrics"]["shield_water_h"]) < 1e-9
    assert np.allclose([o["t_top"] for o in out], ref["hourly"]["T_w_C"].to_numpy(), atol=1e-9)


@pytest.mark.parametrize("bad", [0.0, 0.0099, 0.0501, -0.03])
def test_flow_outside_envelope_refused(bad):
    with pytest.raises(ValueError):
        P.Stepper(0, 2016).step(bad)


def test_energy_closure_and_shield_under_adversarial_flows():
    rng = np.random.default_rng(1)
    flows = rng.uniform(P.FLOW_MIN, P.FLOW_MAX, 24 * 150)
    out = _run(2, 2016, flows=list(flows))
    resid = abs(sum(o["residual_J"] for o in out)) / sum(o["q_coll_J"] for o in out) * 100
    assert resid < 0.1
    assert max(o["t_water_max"] for o in out) <= 75.0
    assert max(o["t_pcm_max"] for o in out) <= 65.0
    assert sum(o["over_limit_h"] for o in out) == 0.0


def test_same_actions_same_trajectory():
    a = _run(1, 2017, hours=500)
    b = _run(1, 2017, hours=500)
    assert [o["t_top"] for o in a] == [o["t_top"] for o in b]


@pytest.mark.parametrize("year", [2006, 2010, 2011, 2015, 2024, 2025])
def test_forbidden_years_refused(year):
    with pytest.raises(PermissionError):
        P.weather(0, year)


def test_years_give_different_weather():
    sums = {y: P.year_arrays(0, y)["ghi"].sum() for y in (2016, 2017, 2018, 2019, 2020, 2021)}
    assert len({round(v, 3) for v in sums.values()}) == 6


def test_final_years_need_preregistration(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "PREREG", tmp_path / "none.json")
    P.weather.cache_clear()
    with pytest.raises(PermissionError):
        P.weather(0, 2022)
    P.weather.cache_clear()
