"""Non-learning controllers. All command only the flow, inside the contract envelope."""
import numpy as np

from o3c import plant as P


class Rule:
    """mode='ghi'  : flow = high when irradiance now >= ghi_thr else low.
       mode='guard': flow = high (the 'cooling' flow) when the top node >= t_thr else low (the base flow)."""

    def __init__(self, mode="ghi", low=0.030, high=0.050, ghi_thr=400.0, t_thr=65.0):
        self.mode, self.low, self.high, self.ghi_thr, self.t_thr = mode, low, high, ghi_thr, t_thr
        self.name = (f"ghi>{ghi_thr:.0f}?{high:.3f}:{low:.3f}" if mode == "ghi"
                     else f"Ttop>{t_thr:.0f}?{high:.3f}:{low:.3f}")

    def reset(self):
        pass

    def act(self, st, last) -> float:
        if self.mode == "ghi":
            return self.high if st.y["ghi"][st.i] >= self.ghi_thr else self.low
        top = st.T[-1]
        return self.high if top >= self.t_thr else self.low


class RandomSafe:
    def __init__(self, seed=0):
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def act(self, st, last) -> float:
        return float(self.rng.uniform(P.FLOW_MIN, P.FLOW_MAX))
