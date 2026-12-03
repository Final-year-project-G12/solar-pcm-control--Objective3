"""
Gymnasium wrapper. One step = one hour; action = collector flow rate only.

Observation (17): GHI, ambient, top and bottom tank temperature, PCM temperature and melt fraction (ESTIMATES
in a real installation), margin to the water guard, previous flow, hour sin/cos, season sin/cos, smart-persistence
GHI forecast +1/+2/+3 h (clear-sky index; never the true future), irradiance now / clear-sky (cloud index),
and the draw expected next hour from the fixed demand schedule.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from o3c import plant as P
from o3c.reward import reward

FLOW_LEVELS = np.round(np.arange(0.010, 0.0501, 0.005), 3)     # 9 discrete flows for DQN / PPO
OBS_DIM = 17


class Observer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_flow, self.kc = P.FLOW_NOMINAL, 1.0

    def __call__(self, st: P.Stepper, last) -> np.ndarray:
        i = min(st.i, st.n - 1)
        y = st.y
        ghi, clear, hod, doy = y["ghi"][i], y["clear"][i], int(y["hod"][i]), int(y["doy"][i])
        if clear > 20.0:
            self.kc = float(np.clip(ghi / clear, 0.0, 1.2))
        fc = [self.kc * y["clear"][min(i + k, st.n - 1)] for k in (1, 2, 3)]
        caps = st.s["n_caps"]
        if caps.sum() > 0 and last is not None:
            t_pcm, f_melt = last["t_pcm"], last["f_melt"]
        else:
            t_pcm, f_melt = float(st.T.mean()), 0.0
        draw = st.s["demand24"][int(y["hod"][min(i + 1, st.n - 1)])]
        h, d = 2 * np.pi * hod / 24.0, 2 * np.pi * doy / 365.0
        return np.array([ghi / 1000.0, (y["tamb"][i] - 25.0) / 15.0, (st.T[-1] - 50.0) / 25.0,
                         (st.T[0] - 40.0) / 25.0, (t_pcm - 50.0) / 15.0, f_melt, (72.0 - st.T[-1]) / 20.0,
                         (self.prev_flow - 0.030) / 0.020, np.sin(h), np.cos(h), np.sin(d), np.cos(d),
                         fc[0] / 1000.0, fc[1] / 1000.0, fc[2] / 1000.0, self.kc, draw / 20.0], dtype=np.float32)


class FlowEnv(gym.Env):
    """Training episodes: random TRAIN year and start day, random stack anchor and initial PCM state."""

    def __init__(self, regime: int, continuous=False, episode_days=14, seed=0, years=P.TRAIN_YEARS):
        super().__init__()
        self.regime, self.continuous, self.hours, self.years = regime, continuous, 24 * episode_days, tuple(years)
        self.observation_space = spaces.Box(-5.0, 5.0, (OBS_DIM,), np.float32)
        self.action_space = (spaces.Box(-1.0, 1.0, (1,), np.float32) if continuous
                             else spaces.Discrete(len(FLOW_LEVELS)))
        self.obs = Observer()
        self._cache = {}
        self.np_random = np.random.default_rng(seed)

    def flow_of(self, action) -> float:
        if self.continuous:
            a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
            return float(np.clip(0.030 + 0.020 * a, P.FLOW_MIN, P.FLOW_MAX))
        return float(FLOW_LEVELS[int(action)])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        year = int(rng.choice(self.years))
        anchor = str(rng.choice(P.ANCHORS))
        key = (year, anchor)
        if key not in self._cache:
            self._cache[key] = P.Stepper(self.regime, year, anchor=anchor)
        self.st = self._cache[key]
        start = 24 * int(rng.integers(0, 365 - self.hours // 24))
        t0 = float(rng.uniform(30.0, 55.0))
        T0 = np.full_like(self.st.s["T0"], t0)
        h0 = self.st.s["h0"]
        mode = int(rng.integers(0, 3))                    # solid / near melt / liquid
        if mode:
            from src.io_utils import get_pcm_properties, load_system_config
            from src.simulation.capsule_enthalpy import enthalpy_of_temperature, pcm_props_from_record
            props = pcm_props_from_record(get_pcm_properties(P.STATE, P.design_of(self.regime)["selected_pcm"]),
                                          load_system_config()["pcm_integration"]["melting_half_width_K"])
            tp = props.Tm_C if mode == 1 else props.Tl_C + 3.0
            h0 = np.full_like(h0, enthalpy_of_temperature(tp, props))
        self.st.reset(start, T0, h0)
        self.end = start + self.hours
        self.obs.reset()
        self.last = None
        return self.obs(self.st, None), {}

    def step(self, action):
        flow = self.flow_of(action)
        o = self.st.step(flow)
        self.obs.prev_flow = flow
        self.last = o
        truncated = self.st.i >= self.end
        return self.obs(self.st, o), float(reward(self.regime, o)), False, bool(truncated), {}


class PolicyController:
    """Wrap a trained SB3 model as a controller for plant.run_year."""

    def __init__(self, model, continuous: bool):
        self.model, self.continuous = model, continuous
        self.obs = Observer()

    def reset(self):
        self.obs.reset()

    def act(self, st, last) -> float:
        o = self.obs(st, last)
        a, _ = self.model.predict(o, deterministic=True)
        if self.continuous:
            flow = float(np.clip(0.030 + 0.020 * float(np.asarray(a).reshape(-1)[0]), P.FLOW_MIN, P.FLOW_MAX))
        else:
            flow = float(FLOW_LEVELS[int(a)])
        self.obs.prev_flow = flow
        return flow
