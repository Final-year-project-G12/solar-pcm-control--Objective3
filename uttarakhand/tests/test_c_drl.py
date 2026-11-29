"""L13 / L14 acceptance tests before any DRL result is used (contract acceptance_test_before_drl_training): the environment's
observation is finite and causal, the reward equals its pre-registered terms, the shield cannot be bypassed through the
environment, the same seed reproduces the same training run (also with the duplicate-OpenMP workaround), and a trained policy
run through the Episode path gives the same actions as through the environment."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np                      # noqa: E402
import pytest                           # noqa: E402

from o3c import roles                   # noqa: E402
from o3c.env import OBS, UKEnv, load_prereg, reward_terms   # noqa: E402

pytestmark = pytest.mark.skipif(not (roles.RESULTS / "l13" / "preregistration.json").exists(),
                                reason="needs the L13 pre-registration")


def test_observation_finite_and_shaped():
    e = UKEnv(1)
    o, _ = e.reset(seed=3)
    assert o.shape == (len(OBS),) and np.isfinite(o).all()
    for k in range(500):
        o, r, d, tr, info = e.step(k % 2)
        assert np.isfinite(o).all() and np.isfinite(r)


def test_reward_is_the_sum_of_its_terms_and_the_shield_holds():
    e = UKEnv(0)
    e.reset(seed=1, options={"reset": "liquid"})
    for k in range(3000):
        _, r, _, _, info = e.step(1)
        assert r == pytest.approx(sum(v for kk, v in info.items() if kk.startswith("r_")))
    s = e.ep.summary() if not e.ep.done else None
    rows = e.ep.rows
    assert sum(x["over_limit_s"] for x in rows) == 0.0 and sum(x["n_hard_violations"] for x in rows) == 0


def test_reward_weights_are_the_preregistered_ones():
    pr = load_prereg()
    e = UKEnv(2)
    assert e.w["w_d"] == pr["weights"]["w_d"] and e.w["lam"] == pr["per_regime"]["2"]["lam"]
    rec = {"action": 0, "loop_available": True, "T_top_max": 50.0, "T_pcm_max": 50.0, "shield_water_s": 0.0,
           "shield_pcm_s": 0.0, "Edel_Wh": 0.0, "Q_unmet_Wh": 0.0, "hour_of_day": 12}
    t = reward_terms(rec, 1, True, e.w, set())
    assert t["r_switch"] == -e.w["w_c"] and t["r_bypass"] == -e.w["w_b"]


def _train(seed):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    m = PPO("MlpPolicy", UKEnv(3), n_steps=256, batch_size=64, seed=seed, device="cpu", verbose=0)
    m.learn(512)
    return np.concatenate([p.detach().numpy().ravel() for p in m.policy.parameters()])


def test_same_seed_same_training_run():
    assert np.array_equal(_train(5), _train(5))


def test_episode_path_matches_environment_path(tmp_path):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from o3c.episode import Episode
    from o3c.policies import SB3Controller
    env = UKEnv(1, domain_randomize=False, stochastic_demand=False, random_initial_water=False, years=[2016])
    m = PPO("MlpPolicy", env, n_steps=256, seed=0, device="cpu", verbose=0)
    m.learn(256)
    m.save(tmp_path / "m.zip")
    # environment path (nominal, solid, year 2016) vs the Episode path used by every evaluation script
    o, _ = env.reset(seed=0, options={"year": 2016, "reset": "solid", "nominal": True})
    ctl = SB3Controller("ppo", str(tmp_path / "m.zip"), 1)
    ep = Episode(1, roles.load_weather(1, 2016, "train"), 150, initial_pcm_state="solid", forecast="anen")
    ctl.reset(ep)
    for _ in range(300):
        a_env = int(m.predict(o, deterministic=True)[0])
        a_ep = ctl.act(ep)
        assert a_env == a_ep
        o, *_ = env.step(a_env)
        ep.step(a_ep)


def test_addendum_A1_is_hash_locked_and_only_changes_lam():
    from o3c.env import L13, addendum_weights, load_addendum
    ad = load_addendum("A1")                          # raises if the file changed after registration
    assert ad["preregistration_sha256"] == (L13 / "preregistration.sha256").read_text().split()[0]
    assert ad["regimes"] == [0, 1, 2]
    for k in ad["regimes"]:
        w = addendum_weights("A1", k)
        assert set(w) == {"lam"} and w["lam"] > load_prereg()["per_regime"][str(k)]["lam"]
        env = UKEnv(k, years=[2016], weights_override=w)
        base = {**load_prereg()["weights"], **load_prereg()["per_regime"][str(k)]}
        assert env.w == {**base, "lam": w["lam"]}
    assert addendum_weights(None, 0) == {}


@pytest.mark.parametrize("mode", ["anen", "smart", "perfect", "none"])
def test_forecast_mode_scaler_keeps_forecast_fields_in_distribution(mode):
    """Regression: the AnEn scaler put fc_valid at |z| ~ 3000 in other modes, so the OOD guard replaced every hour with B0."""
    from o3c.controllers import B0AlwaysOn
    from o3c.env import ObsBuilder, load_norm
    from o3c.episode import Episode
    nm = load_norm(0, mode)
    mu, sd = np.asarray(nm["mean"]), np.asarray(nm["std"])
    ep = Episode(0, roles.load_weather(0, 2016, "train"), 150, initial_pcm_state="solid", forecast=mode)
    ob, c = ObsBuilder(ep, np.random.default_rng(0)), B0AlwaysOn()
    fc = [i for i, f in enumerate(OBS) if f.startswith("fc_")]
    for _ in range(24 * 20):
        z = np.abs((ob.vector() - mu) / sd)
        assert z[fc].max() < 6, (mode, [OBS[i] for i in fc if z[i] >= 6])
        ob.update_hygiene(ep.step(c.act(ep)))
