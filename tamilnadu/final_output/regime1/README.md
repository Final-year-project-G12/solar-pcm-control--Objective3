# Regime 1 (RT57HC)

Written by `python -m o3c.final_output` from `results_o3c/`. Simulation only.

## Final test 2022-23, mean per year

| Controller | Delivered kWh | Overheat-guard h | Over-limit h |
|---|---|---|---|
| B0 | 1346 | 823 | 0 |
| B1 | 1309 | 497 | 0 |
| DQN | 1373 | 500 | 0 |
| PPO | 1389 | 626 | 0 |
| SAC | 1378 | 565 | 0 |

SAC **does NOT beat** the tuned rule B1 (delivery at least equal and guard hours at most equal).
SAC minus the plain water tank: +172 kWh and +342 guard hours.

## Controller
- SAC policy: `sac_policy.npz` (source model `results_o3c/models/sac_r1_s0/best_model.zip`).
- Fallback B1: flow 0.050 kg/s, switching to 0.010 at top-node 68 C.

## Files
- `final_2022_23.csv` (rows of `results_o3c/final_summary.csv`)
- `final_2022_23_by_year_and_anchor.csv` (rows of `results_o3c/final_raw.csv`)
- `validate_2020_21.csv` (rows of `results_o3c/validate_confirm_summary.csv`)
- `plain_tank.csv` (rows of `results_o3c/plain_tank_comparison.csv`)
- `sensor_faults.csv` (rows of `results_o3c/fault_stress.csv`)
- `all_seeds.csv` (rows of `results_o3c/benchmark_all_runs.csv`)
- `forecast_error.csv` (rows of `results_o3c/forecast_error.csv`)
- `forecast_effect.csv` (rows of `results_o3c/forecast_effect.csv`)
