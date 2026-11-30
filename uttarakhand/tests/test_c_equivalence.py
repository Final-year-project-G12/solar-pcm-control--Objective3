"""L10 / O3-1 / gate G5: 8760 hourly steps of the unchanged O2 kernel equal O2's own full-year run_case to 1e-9 on the
100 L / 175 L/day plant with the INSTALLED design of every regime (PCM tanks in regimes 0-2, water-only in regime 3), at the
training (150 s) and the selection / test (18.75 s) time steps; also for the three PCM reset states, the other stack
anchors and the water-only twin."""
import numpy as np
import pytest

from o3c import bridge as br
from o3c import roles
from o3c.stepper import BYPASS, ENABLE, HourlyStepper

COLS = [("T_w_C", "T_top"), ("T_w_mean_C", "T_mean"), ("T_bottom_C", "T_bottom"), ("T_w_min_C", "T_top_min"),
        ("T_w_max_C", "T_top_max"), ("T_pcm_C", "T_pcm"), ("f_melt", "f_melt"), ("Q_pcm_Wh", "Q_pcm_Wh"),
        ("Edel_target_Wh", "Edel_Wh"), ("Q_collector_Wh", "Q_coll_Wh"), ("Q_unmet_Wh", "Q_unmet_Wh"),
        ("E_stored_kWh", "E_stored_kWh"), ("E_rec45_kWh", "E_rec_kWh"), ("draw_kg", "draw_kg"),
        ("vol_ge_target_kg", "vol_ge_target_kg")]
RTOL = 1e-9
YEAR = {0: 2016, 1: 2017, 2: 2018, 3: 2019}


def _same(hourly, rows):
    for ref_col, key in COLS:
        np.testing.assert_allclose(np.array([r[key] for r in rows]), hourly[ref_col].to_numpy(), rtol=RTOL, atol=1e-12,
                                   err_msg=ref_col)


def _year(regime, w, dt, **kw):
    ref = br.run_case_for(regime, w, dt, **kw)
    st = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], dt, **kw), w)
    rows = [st.step(ENABLE) for _ in range(len(w))]
    return ref, st, rows


@pytest.mark.parametrize("dt", [150, 18.75])
@pytest.mark.parametrize("regime", [0, 1, 2, 3])
def test_full_year_equivalence(regime, dt):
    w = roles.load_weather(regime, YEAR[regime], "train")
    ref, st, rows = _year(regime, w, dt)
    _same(ref["hourly"], rows)
    m = ref["metrics"]
    assert st.case.has_pcm == (regime != 3)
    assert sum(r["shield_water_s"] for r in rows) / 3600 == pytest.approx(m["shield_water_h"], rel=RTOL)
    assert sum(r["shield_pcm_s"] for r in rows) / 3600 == pytest.approx(m["shield_pcm_h"], rel=RTOL, abs=1e-12)
    assert sum(r["over_limit_s"] for r in rows) == 0.0
    assert max(r["max_water_C"] for r in rows) == pytest.approx(m["max_water_temp_C"], rel=RTOL)
    assert np.array_equal(st.T, ref["hourly"].attrs["node_T"][-1])
    assert st.residual_pct() < 0.1


@pytest.mark.parametrize("state", ["solid", "mid", "liquid"])
def test_reset_states(state):
    """Contract reset_scenarios reach the kernel exactly as in O2's run_case (regime 1: the smallest PCM margin)."""
    w = roles.load_weather(1, 2016, "train")
    ref, st, rows = _year(1, w, 150, initial_pcm_state=state)
    _same(ref["hourly"], rows)
    f0 = rows[0]["f_melt"]
    assert {"solid": f0 < 0.5, "mid": True, "liquid": f0 > 0.5}[state]


def test_reset_states_differ():
    w = roles.load_weather(1, 2016, "train").iloc[:24]
    h0 = {s: br.build_kernel_case(1, w.iloc[:1], 150, initial_pcm_state=s).h0 for s in ("solid", "mid", "liquid")}
    assert h0["solid"].max() < h0["mid"].max() < h0["liquid"].max()
    with pytest.raises(ValueError):
        br.build_kernel_case(1, w.iloc[:1], 150, initial_pcm_state="half")


@pytest.mark.parametrize("anchor", ["bottom", "top"])
def test_other_stack_anchors(anchor):
    """Regime 0 (staggered stack, 7 of 10 nodes) moves with the anchor; regime 2's radial layout fills every node, so its
    anchor changes nothing (the D9 robustness case is void there)."""
    w = roles.load_weather(0, 2017, "train")
    ref, st, rows = _year(0, w, 150, stack_anchor=anchor)
    _same(ref["hourly"], rows)
    centre = br.build_kernel_case(0, w.iloc[:1], 150)
    assert not np.array_equal(st.case.n_caps, centre.n_caps) and st.case.n_caps.sum() == centre.n_caps.sum()
    w2 = w.iloc[:1]
    assert np.array_equal(br.build_kernel_case(2, w2, 150, stack_anchor=anchor).n_caps, br.build_kernel_case(2, w2, 150).n_caps)


def test_water_only_twin():
    w = roles.load_weather(0, 2019, "train")
    ref, st, rows = _year(0, w, 150, water_only=True)
    _same(ref["hourly"], rows)
    assert not st.case.has_pcm and st.case.pcm is None
    assert sum(r["shield_pcm_s"] for r in rows) == 0.0


def test_bypass_mask_equals_zero_sun_hours():
    for regime in (1, 3):
        dt = 150
        w = roles.load_weather(regime, 2016, "train")
        sched = np.random.default_rng(3).random(len(w)) < 0.3
        masked = w.copy()
        masked.loc[sched, "GHI_Wm2"] = 0.0
        ref = br.run_case_for(regime, masked, dt)["hourly"]
        st = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], dt), w)
        rows = [st.step(BYPASS if s else ENABLE) for s in sched]
        _same(ref, rows)
        assert sum(r["Q_coll_Wh"] for r in rows) < 0.95 * br.run_case_for(regime, w, dt)["hourly"]["Q_collector_Wh"].sum()


def test_overrides_and_secondary_target():
    """Initial water temperature, collector and mains perturbations and the 50 C accounting reach the kernel exactly as in O2's
    run_case; the 50 C case has identical temperatures (the target is accounting only)."""
    for regime in (2, 3):
        dt = 150
        w = roles.load_weather(regime, 2018, "train")
        for kw in ({"initial_water_C": 55.0}, {"target_C": 50.0}, {"fr_tau_alpha_factor": 0.9}, {"mains_override_C": 5.0}):
            ref = br.run_case_for(regime, w, dt, **kw)["hourly"]
            st = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], dt, **kw), w)
            _same(ref, [st.step(ENABLE) for _ in range(len(w))])
        a = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], dt), w)
        b = a.clone(a.case.with_target(50.0))
        ra = [a.step(ENABLE) for _ in range(500)]
        rb = [b.step(ENABLE) for _ in range(500)]
        assert [r["T_top"] for r in ra] == [r["T_top"] for r in rb]
        assert [r["f_melt"] for r in ra] == [r["f_melt"] for r in rb]
        # delivery counts energy up to the target (min(T, target) - mains): the 50 C figure is never below the 45 C one
        assert all(y["Edel_Wh"] >= x["Edel_Wh"] - 1e-9 for x, y in zip(ra, rb))
        assert sum(r["Edel_Wh"] for r in rb) > sum(r["Edel_Wh"] for r in ra)


def test_clone_replays_identically():
    for regime in (0, 3):
        w = roles.load_weather(regime, 2019, "train")
        st = HourlyStepper(br.build_kernel_case(regime, w.iloc[:1], 150), w)
        for _ in range(4000):
            st.step(ENABLE)
        c = st.clone()
        acts = np.random.default_rng(1).integers(0, 2, 200)
        r1 = [(s["T_top"], s["f_melt"]) for s in (st.step(a) for a in acts)]
        r2 = [(s["T_top"], s["f_melt"]) for s in (c.step(a) for a in acts)]
        assert r1 == r2
