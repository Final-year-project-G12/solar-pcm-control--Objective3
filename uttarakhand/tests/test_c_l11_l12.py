"""L11-L13 building blocks: the Episode reproduces O2; controllers only see the past; forecasters are causal; the near-oracle and
the MPC run on copies of the real kernel and never touch the plant state; demand curves are O2's."""
import numpy as np
import pytest

from o3c import bridge as br
from o3c import controllers as C
from o3c import roles
from o3c.demand import EpisodeDemand, curve24
from o3c.episode import Episode, run
from o3c.forecast import smart_kc


def test_episode_b0_equals_o2_run_case():
    w = roles.load_weather(1, 2018, "train")
    ep = run(C.B0AlwaysOn(), Episode(1, w, 150, initial_pcm_state="solid"))
    ref = br.run_case_for(1, w, 150, initial_pcm_state="solid")
    s = ep.summary()
    assert s["E_del_annual_kWh"] == pytest.approx(ref["tes"]["E_del45_annual_kWh"], rel=1e-9)
    assert s["shield_h"] == pytest.approx(ref["metrics"]["shield_water_h"] + ref["metrics"]["shield_pcm_h"], rel=1e-9)


def test_secondary_twin_has_identical_temperatures_and_more_delivery():
    w = roles.load_weather(2, 2017, "train").iloc[:24 * 20].reset_index(drop=True)
    ep = run(C.B1Reactive(66, 59), Episode(2, w, 150, secondary=True))
    assert [r["T_top"] for r in ep.rows] == [r["T_top"] for r in ep.rows50]
    assert ep.summary()["E_del_annual_50C_kWh"] > ep.summary()["E_del_annual_kWh"]


def test_view_uses_only_the_previous_hour():
    w = roles.load_weather(0, 2019, "train").iloc[:48].reset_index(drop=True)
    ep = Episode(0, w, 150)
    for _ in range(12):
        ep.step(1)
    v = ep.view()
    assert v["GHI_prev"] == pytest.approx(w.GHI_Wm2.iloc[11]) and v["t"] == 12
    assert v["T_top"] == ep.rows[-1]["T_top"]


@pytest.mark.parametrize("mode", ["smart"])
def test_forecast_is_causal(mode):
    w = roles.load_weather(1, 2019, "train")
    ep = Episode(1, w, 150, forecast=mode)
    t = 4000
    f0 = ep.forecaster.ghi(t, 6).copy()
    w2 = w.copy()
    w2.loc[t:, "GHI_Wm2"] = w2.loc[t:, "GHI_Wm2"] * 0.3 + 7.0      # change the hour being decided and everything after it
    f1 = Episode(1, w2, 150, forecast=mode).forecaster.ghi(t, 6)
    assert np.allclose(f0, f1)


def test_smart_kc_uses_previous_hour():
    ghi = np.array([0, 0, 100, 300, 500, 0], float)
    cs = np.array([0, 0, 200, 400, 500, 0], float)
    kc = smart_kc(ghi, cs)
    assert kc[3] == pytest.approx(0.5) and kc[4] == pytest.approx(0.75) and kc[5] == pytest.approx(1.0)


def test_mpc_and_oracle_do_not_touch_the_plant():
    from o3c.oracle import near_oracle
    w = roles.load_weather(0, 2016, "train").iloc[24 * 160:24 * 163].reset_index(drop=True)
    ep = Episode(0, w, 150)
    m = C.B3MPC()
    m.reset(ep)
    for _ in range(14):                     # to a sunny hour
        ep.step(1)
    T, h = ep.plant.T.copy(), ep.plant.h.copy()
    a = m.act(ep)
    assert a in (0, 1) and np.array_equal(T, ep.plant.T) and np.array_equal(h, ep.plant.h) and ep.t == 14
    acts = near_oracle(0, w, "shield")
    assert acts.shape == (len(w),) and set(np.unique(acts)) <= {0, 1}
    s_or = run(C.FixedActions(acts), Episode(0, w, 150)).summary()
    s_b0 = run(C.B0AlwaysOn(), Episode(0, w, 150)).summary()
    assert s_or["shield_h"] <= s_b0["shield_h"] + 1e-9


def test_demand_is_o2s_175_curve():
    w = roles.load_weather(3, 2016, "train").iloc[:1]
    c = br.build_kernel_case(3, w, 150)
    assert np.allclose(curve24(), c.demand24) and c.demand24.sum() == pytest.approx(175.0)
    d = EpisodeDemand(365, c.demand24, "stochastic", np.random.default_rng(0), br.load_config()["demand"]["stochastic"])
    assert d.days.shape == (365, 24) and 0.9 < d.days.sum(axis=1).mean() / 175.0 < 1.1


def test_b1_bypasses_only_on_its_thresholds():
    w = roles.load_weather(0, 2019, "train").iloc[24 * 120:24 * 127].reset_index(drop=True)
    ep = run(C.B1Reactive(66, 59), Episode(0, w, 150))
    prev = None
    for r in ep.rows:
        if prev is not None and r["action"] == 0:
            assert prev["T_top"] >= 66 or prev["T_pcm"] >= 59
        prev = r
