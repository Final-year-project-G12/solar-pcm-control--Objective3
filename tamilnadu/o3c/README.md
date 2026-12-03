# Objective 3 on the rebuilt common plant (Tamil Nadu)

Plant (sealed by Objective 2, unchanged here): 100 L tank, 2.0 m2 collector, 175 L/day at 45 C, 10-node tank with
PCM enthalpy; PureTemp 58 (regime 0), RT57HC (regimes 1, 2); 140 capsules, R_in 40 mm, staggered.
**The only action is collector flow, 0.010-0.050 kg/s.** Simulation only.

## Result (2022-23, pre-registered, run once; 37.5 s, three stack anchors, mean per year)

Delivered = energy up to 45 C [kWh/yr]. Guard = overheat-guard hours [h/yr]. Hours over a hard limit: 0 in every run.

| Controller | R0 delivered / guard | R1 delivered / guard | R2 delivered / guard |
|---|---|---|---|
| B0, constant 0.030 | 1150 / 1343 | 1346 / 823 | 1166 / 1291 |
| B1, tuned rule | 1098 / 807 | 1309 / 497 | 1108 / 776 |
| **SAC (primary)** | **1136 / 772** | **1378 / 565** | **1177 / 677** |
| DQN | 1138 / 802 | 1373 / 500 | 1156 / 741 |
| PPO | 1145 / 728 | 1389 / 626 | 1164 / 669 |

SAC against B0: delivery -1.3 % / +2.4 % / +1.0 %, guard hours -42 % / -31 % / -48 %.

SAC against B1, using the pre-declared test (delivery at least equal AND guard hours at most equal):
- **Regime 0: beats B1** (+38 kWh, -35 h).
- **Regime 1: does NOT beat B1** (+69 kWh but +68 h; a trade-off).
- **Regime 2: beats B1** (+69 kWh, -99 h).

What this does and does not show:
- The gain over the rule is mainly **delivery**; the guard-hour advantage is small (35 and 99 h) or negative.
- PPO cuts more guard hours than SAC in regimes 0 and 2. SAC stays primary because it was chosen on 2020-21 by the
  pre-declared rule; the final years are not used to re-pick.
- DQN also beats B1 in regimes 0 and 2 and misses it in regime 1 by 3 h.
- The choice of SAC is weak: all 45 runs passed the gate, and seed-to-seed spread is larger than the gaps between
  algorithms (`results_o3c/benchmark_summary.csv`). The deployed policy is the best seed picked on 2020-21.
- Learning is noisy and not clearly converged at 300k steps (`figures/learning_curves.png`).
- The "top" stack anchor removes almost all of the advantage over B0-vs-B1 in regime 0; results depend on where the
  capsules sit.

## Against the plain water tank (no PCM), 2022-23

Plain tank = water-only twin at constant 0.030 kg/s. This comparison was added after the final run and changed no controller.

| SAC minus plain tank | Regime 0 | Regime 1 | Regime 2 |
|---|---|---|---|
| Delivered energy [kWh/yr] | **+123** | **+172** | **+147** |
| Overheat-guard hours [h/yr] | +289 (worse) | +342 (worse) | +300 (worse) |

All three SAC controllers deliver more than the plain tank; **none has fewer overheat-guard hours than the plain tank**.
For comparison, PCM at constant flow is +860 / +600 / +914 guard hours, so SAC removes much of the extra but not all.
Full table (all controllers, both periods): `results_o3c/plain_tank_comparison.csv`.

## Sensor faults (selected SAC, 2020-21, 150 s, centre anchor)

| Fault | Guard hours R0 / R1 / R2 |
|---|---|
| none | 577 / 552 / 608 |
| irradiance 1 h old | 571 / 553 / 576 |
| sensor noise | 579 / 553 / 607 |
| tank sensors +2 C | 587 / 544 / 566 |
| PCM estimate lost | 582 / 622 / 800 |
| **irradiance sensor dead** | **1395 / 783 / 1293** (about the same as constant flow) |

No fault produced time over a hard limit (the shield is inside the physics kernel and sees the true state).
**A dead irradiance sensor removes the benefit: fall back to B1, which needs only the top tank temperature.**

## Method
- Environment: O2's compiled kernel called one hour at a time (`plant.py`); matches O2's annual run to ~1e-11 kWh.
  Control step 1 h; physics substep 150 s (training, search), 37.5 s (confirmation, final).
- Weather: train 2016-19, validate 2020-21, final 2022-23. 2006-15 and 2024-25 are refused by the code.
- Reward: `(E_del45 - 0.10 x guard_hours) / e0 - 100 x over_limit_hours`, e0 = water-only twin's mean hourly
  delivery on 2016-19 (`reward_normalisers.json`). The 0.10 exchange rate was chosen on a 2020-21 headroom run.
- Observation (17): see `env.py`. Forecast = smart persistence of the clear-sky index.
- Benchmark: DQN, PPO, SAC x 3 regimes x 5 seeds x 300k steps, same environment, reward and checkpoint rule.
- B1: flow 0.050 kg/s, dropping to 0.010 when the top node reaches 68 / 68 / 65 C. Re-tuning over all three anchors
  (`b1a.py`) selected the same settings.
- Contract: `c24` 33/33 passed. Baseline paired gains on 2020-21 are 129.5 / 117.2 / 120.1 kWh/yr, equal to the
  contract's values for those years and within the core band of the sealed 137.3 / 122.4 / 134.0 (which were measured
  on 2006-10; those years were not loaded).

## Limits
- Collector F_R does not depend on flow, so part of the flow behaviour is a model artefact.
- F_R*tau-alpha and F_R*U_L were not re-fitted for 2.0 m2.
- 2020-21 chose the O2 design, the reward rate, B1 and the policies. 2022-23 were already seen by O2 at constant flow.
- Policies observe the irradiance of the hour being controlled (the 1-hour-old test shows no loss).
- The AI policies were not retrained for the water-only tank, so the guard-hour reduction is not shown to be PCM-specific
  (the B1 rule on the plain tank loses delivery and adds guard hours).
- Not built: recurrent PPO, MPC, forecast-aware rule. The contract's charge/discharge/bypass actions are not used.

## Portal and deployment files

`streamlit run o3c/portal.py` replays a window for the plain tank, constant flow, the rule and SAC side by side.
The three selected SAC actors are exported to `results_o3c/deploy/sac_r{0,1,2}.npz` (plain numpy, checked against the
trained models to within 3e-6 in action).

## Reproduce (from the `objective3` folder)

Set `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS` and `MKL_NUM_THREADS` to 1 first.

```
python -m pytest tests_o3c -q
python -m o3c.acceptance
python -m o3c.headroom --oracle
python -m o3c.normalisers
python -m o3c.b1
python -m o3c.train --grid --workers 5     # about 5 h on a 10-core laptop
python -m o3c.evaluate select
python -m o3c.evaluate faults
python -m o3c.plain_tank
python -m o3c.export_numpy
python -m o3c.plots
```

`prereg` and `final` have been run and refuse to run again. Dashboard: `results_o3c/dashboard.html`.
