# Handoff to Objective 4 (Tamil Nadu, common plant)

## Controller
| Regime | Policy (relative to `results_o3c/`) | Fallback B1: base flow, switch to 0.010 at top-node T |
|---|---|---|
| 0 | `models/sac_r0_s4/best_model.zip` | 0.050 kg/s, 68 C |
| 1 | `models/sac_r1_s0/best_model.zip` | 0.050 kg/s, 68 C |
| 2 | `models/sac_r2_s1/best_model.zip` | 0.050 kg/s, 65 C |

Hashes: `preregistration.json` (`model_sha256`, `code_sha256`). Regime 1: SAC does not beat B1 on guard hours.

Load and run:

```python
from o3c import plant as P
from o3c.evaluate import controller, specs
import json
picks = json.loads((P.ROOT / "results_o3c" / "preregistration.json").read_text())["picks"]
ctl = controller(specs(picks)[0]["SAC"], 0)          # regime 0
st, last = P.Stepper(0, 2020), None
ctl.reset()
flow = ctl.act(st, last)
last = st.step(flow)
```

The same three actors without torch (`results_o3c/deploy/sac_r{0,1,2}.npz`):

```python
from o3c.numpy_policy import sac_controller
ctl = sac_controller(0)      # same .reset() / .act(stepper, last) interface
```

## Interface
- Called once per hour. Output: collector flow in [0.010, 0.050] kg/s = `0.030 + 0.020 * a`, `a` in [-1, 1].
- Input: 17 float32 values, in this order and scaling:

| # | Signal | Scaling |
|---|---|---|
| 0 | irradiance GHI | /1000 |
| 1 | ambient temperature | (T-25)/15 |
| 2 | top tank temperature | (T-50)/25 |
| 3 | bottom tank temperature | (T-40)/25 |
| 4 | PCM temperature (estimate) | (T-50)/15 |
| 5 | melt fraction (estimate) | 0-1 |
| 6 | margin to water guard | (72-T_top)/20 |
| 7 | previous flow | (m-0.030)/0.020 |
| 8-9 | hour of day sin, cos | |
| 10-11 | day of year sin, cos | |
| 12-14 | GHI forecast +1, +2, +3 h = clear-sky index x clear-sky GHI | /1000 |
| 15 | clear-sky index (held when clear-sky GHI <= 20) | 0-1.2 |
| 16 | draw expected next hour (`demand24`) | /20 |

At the first step the previous flow is 0.030 and the PCM estimate is the mean tank temperature with melt 0.

## Safety (do not move into the policy)
Bypass at 72 C water / 62 C PCM; hard limits 75 / 65 C. In simulation this is inside the physics kernel. A real or
software-in-the-loop controller must implement it separately, with its own sensors.

## Must be handled in Objective 4
- Irradiance sensor invalid -> use B1 (the policy otherwise performs like constant flow).
- PCM estimate unavailable -> guard hours rise in regimes 1 and 2; B1 is the safer choice.
- Training saw the irradiance of the hour being controlled; a 1-hour-old reading was tested and was not worse.
- Commands outside 0.010-0.050 kg/s are rejected by `Stepper.step`.
- Software: trained on Python 3.14, stable-baselines3 2.9.2, torch 2.13 (CPU). Exported to numpy; not to ONNX or C.
- `objective4_software_in_loop/` was built for the old 2.5 m2 plant and its controller; rebuild it against this file.
- Everything here is simulation; see the limits in `o3c/README.md`.
