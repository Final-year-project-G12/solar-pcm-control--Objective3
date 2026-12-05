"""
Post-hoc check of the forecast inputs, 2020-21 only.   python -m o3c.forecast_check

1. Error of the smart-persistence irradiance forecast the policy sees, against plain persistence.
2. The selected SAC actors with their three forecast inputs unchanged, set to zero, or replaced by the true future.
Changes no controller. The final years 2022-23 are not loaded.
"""
import numpy as np
import pandas as pd

from o3c import plant as P
from o3c.numpy_policy import sac_controller

OUT = P.ROOT / "results_o3c"


def errors() -> pd.DataFrame:
    """RMSE [W/m2] over hours with clear-sky irradiance above 20 W/m2."""
    rows = []
    for r in (0, 1, 2):
        err = {k: [[], [], []] for k in ("smart", "plain")}
        mean = []
        for year in P.VALIDATE_YEARS:
            a = P.year_arrays(r, year)
            g, c, kc = a["ghi"], a["clear"], 1.0
            for i in range(len(g) - 3):
                if c[i] > 20:
                    kc = float(np.clip(g[i] / c[i], 0, 1.2))
                for k in (1, 2, 3):
                    if c[i + k] > 20:
                        err["smart"][k - 1].append(kc * c[i + k] - g[i + k])
                        err["plain"][k - 1].append(g[i] - g[i + k])
            mean.append(g[c > 20].mean())
        for k in range(3):
            rows.append({"regime": r, "hours_ahead": k + 1,
                         "rmse_smart_persistence": np.sqrt(np.mean(np.square(err["smart"][k]))),
                         "rmse_plain_persistence": np.sqrt(np.mean(np.square(err["plain"][k]))),
                         "mean_daylight_ghi": np.mean(mean)})
    return pd.DataFrame(rows)


class AlteredForecast:
    """The selected SAC actor with observation entries 12-14 changed."""

    def __init__(self, regime: int, mode: str):
        self.ctl, self.mode = sac_controller(regime), mode
        self.predict = self.ctl.model.predict
        self.ctl.model.predict = self._predict
        self.st = None

    def _predict(self, obs, deterministic=True):
        obs = obs.copy()
        if self.mode == "zero":
            obs[12:15] = 0
        if self.mode == "perfect":
            obs[12:15] = [self.st.y["ghi"][min(self.st.i + k, self.st.n - 1)] / 1000 for k in (1, 2, 3)]
        return self.predict(obs)

    def reset(self):
        self.ctl.reset()

    def act(self, st, last):
        self.st = st
        return self.ctl.act(st, last)


def effect() -> pd.DataFrame:
    """Mean per year over 2020-21, 150 s substep, centre stack anchor."""
    rows = []
    for r in (0, 1, 2):
        for mode in ("as_trained", "zero", "perfect"):
            years = [P.run_year(r, y, AlteredForecast(r, mode)) for y in P.VALIDATE_YEARS]
            rows.append({"regime": r, "forecast_inputs": mode,
                         "g_annual": np.mean([x["g_annual"] for x in years]),
                         "shield_h": np.mean([x["shield_h"] for x in years]),
                         "over_limit_h": np.mean([x["over_limit_h"] for x in years])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name, df in (("forecast_error.csv", errors()), ("forecast_effect.csv", effect())):
        df.to_csv(OUT / name, index=False)
        print(df.round(1).to_string(index=False))
