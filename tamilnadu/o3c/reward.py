"""
Reward (weights chosen by Objective 3; the contract deliberately gives none).

  r_t = [ E_del45_t  -  LAMBDA * shield_h_t ] / e0(regime)  -  W_VIOL * over_limit_h_t

  E_del45_t     energy delivered up to 45 C in the hour [kWh]
  shield_h_t    shield-water + shield-PCM time in the hour [h]
  e0            water-only twin's mean hourly E_del45 over the TRAIN years (normaliser)
  LAMBDA        exchange rate: kWh of delivery one shield-hour is worth = 0.10, the SAME physical
                number in every regime. Basis (validate-year headroom run, before any learning): the
                best simple rule gives up about 0.05-0.08 kWh per shield-hour it removes, so 0.10 makes
                removing guard hours worthwhile without making delivery negligible.
  W_VIOL        100 per hour over a HARD limit (75 C water / 65 C PCM); the shield should make this 0.

No bypass-switch term (the action is flow only; there is no mode) and no pump energy (the model's
pressure drop covers the capsule bed only).
"""
import json
from functools import lru_cache

from o3c import plant as P

LAMBDA = 0.10
W_VIOL = 100.0


@lru_cache(maxsize=1)
def normalisers() -> dict:
    return json.loads((P.ROOT / "results_o3c" / "reward_normalisers.json").read_text())


def reward(regime: int, o: dict) -> float:
    e0 = normalisers()[str(regime)]["twin_edel_kWh_yr"] / 8760.0
    shield = o["shield_water_h"] + o["shield_pcm_h"]
    return (o["edel_kWh"] - LAMBDA * shield) / e0 - W_VIOL * o["over_limit_h"]
