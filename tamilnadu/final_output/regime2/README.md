# Regime 2 (RT57HC)

Written by `python -m o3c.final_output` from `results_o3c/`. Simulation only.

## Final test 2022-23, mean per year

| Controller | Delivered kWh | Overheat-guard h | Over-limit h |
|---|---|---|---|
| B0 | 1166 | 1291 | 0 |
| B1 | 1108 | 776 | 0 |
| DQN | 1156 | 741 | 0 |
| PPO | 1164 | 669 | 0 |
| SAC | 1177 | 677 | 0 |

SAC **beats** the tuned rule B1 (delivery at least equal and guard hours at most equal).
SAC minus the plain water tank: +146 kWh and +300 guard hours.

## Controller
- SAC policy: `sac_policy.npz` (source model `results_o3c/models/sac_r2_s1/best_model.zip`).
- Fallback B1: flow 0.050 kg/s, switching to 0.010 at top-node 65 C.

## Files
- `final_2022_23.csv` (rows of `results_o3c/final_summary.csv`)
- `final_2022_23_by_year_and_anchor.csv` (rows of `results_o3c/final_raw.csv`)
- `validate_2020_21.csv` (rows of `results_o3c/validate_confirm_summary.csv`)
- `plain_tank.csv` (rows of `results_o3c/plain_tank_comparison.csv`)
- `sensor_faults.csv` (rows of `results_o3c/fault_stress.csv`)
- `all_seeds.csv` (rows of `results_o3c/benchmark_all_runs.csv`)
- `forecast_error.csv` (rows of `results_o3c/forecast_error.csv`)
- `forecast_effect.csv` (rows of `results_o3c/forecast_effect.csv`)
