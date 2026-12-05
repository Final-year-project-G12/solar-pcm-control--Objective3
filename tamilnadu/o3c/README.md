# o3c - code (shared by all three regimes)

| File | Does | Writes into `results_o3c/` |
|---|---|---|
| `plant.py`*, `env.py`*, `reward.py`*, `controllers.py`* | plant stepper, environment, reward, rules | |
| `train.py` | DQN / PPO / SAC training | `models/` |
| `normalisers.py`, `headroom.py`, `b1.py`, `b1a.py` | reward scale, headroom, rule tuning | `reward_normalisers.json`, `headroom_*`, `b1*` |
| `acceptance.py` | contract acceptance runs | `acceptance_*` |
| `evaluate.py`* | selection, pre-registration, final test, faults | `benchmark_*`, `validate_confirm_*`, `selection.json`, `final_*`, `fault_stress.csv` |
| `plain_tank.py`, `forecast_check.py` | post-hoc comparisons | `plain_tank_comparison.csv`, `forecast_*.csv` |
| `plots.py` | figures and dashboard | `figures/`, `dashboard.html` |
| `export_numpy.py`, `numpy_policy.py` | SAC actors without torch | `deploy/` |
| `portal.py` | Streamlit replay | |
| `final_output.py` | per-regime grouping | `../final_output/` |

\* Hashed by the pre-registration: do not edit.

See `../docs/HOW_TO_RUN.md` and `../docs/METHOD.md`.
