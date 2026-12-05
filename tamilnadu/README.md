# Objective 3, Tamil Nadu: AI flow control of a PCM solar water heater

Rebuilt on the common plant: 100 L tank, 2.0 m2 collector, 175 L/day at 45 C. The controller sets **only the collector
flow rate** (0.010-0.050 kg/s). One SAC (AI) model per climate regime. Software simulation only.

![Against the plain tank](results_o3c/figures/plain_tank.png)

## Result on 2022-23 (pre-registered, run once)

| SAC (AI) compared with | Regime 0 | Regime 1 | Regime 2 |
|---|---|---|---|
| Plain tank: delivered energy [kWh/yr] | +123 | +172 | +147 |
| Plain tank: overheat-guard hours [h/yr] | +289 (worse) | +342 (worse) | +300 (worse) |
| PCM at constant flow: delivery | -1.3 % | +2.4 % | +1.0 % |
| PCM at constant flow: guard hours | -42 % | -31 % | -48 % |
| Tuned simple rule: beats it on both counts? | yes | **no** (trade-off) | yes |

All three AI models deliver more hot water than the plain tank. None has fewer overheat-guard hours than the plain tank.
No run spent time over a hard temperature limit. The plain-tank comparison was added after the final run.

## Where things are
| Path | Content |
|---|---|
| [`final_output/OBJ3_FINAL_OUTPUT.md`](final_output/OBJ3_FINAL_OUTPUT.md) | **start here**: results, forecast check, sensor faults |
| `final_output/regime0/` `regime1/` `regime2/` | per-regime result tables and SAC policy |
| [`final_output/reports/O4_HANDOFF.md`](final_output/reports/O4_HANDOFF.md) | controller interface for Objective 4 |
| [`docs/METHOD.md`](docs/METHOD.md), [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md) | method, limits, commands |
| `o3c/`, `tests_o3c/` | code and tests |
| `results_o3c/` | everything the code wrote, pre-registration, the three SAC models (`models/`, `deploy/`) |
| `../deploy/vendor/objective2-tamilnadu/` | the Objective 2 files the simulator reads |

Only the three deployed SAC models are stored here; the other trained models are summarised in the CSV files but not
uploaded. The earlier 2.5 m2 / 300 L study was removed; it remains in the Git history.

## Run (from the repository root)
```
streamlit run streamlit_app.py            # all states
streamlit run tamilnadu/o3c/portal.py     # Tamil Nadu only
cd tamilnadu && python -m pytest tests_o3c -q
```
The portal replays 2016-2021 weather. The live-weather mode of the old portal was not rebuilt.
