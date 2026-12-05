# Objective 3 final output - Tamil Nadu, common plant

AI control of the collector pump flow of a PCM solar water heater. **Software simulation only.**

## The plant
100 L tank, 2.0 m2 collector, 175 L/day at 45 C, 10-node tank with PCM enthalpy; PureTemp 58 (regime 0),
RT57HC (regimes 1 and 2); 140 capsules, R_in 40 mm, staggered. Sealed by Objective 2 and unchanged here.
**The only action is collector flow, 0.010-0.050 kg/s, once per hour.**

## Final test, 2022-23 (pre-registered, run once)
37.5 s substep, three stack anchors, mean per year. Delivered = energy up to 45 C [kWh/yr].
Guard = overheat-guard hours [h/yr]. Time over a hard limit was 0 in every run.

| Controller | R0 delivered / guard | R1 delivered / guard | R2 delivered / guard |
|---|---|---|---|
| B0, constant 0.030 | 1150 / 1343 | 1346 / 823 | 1166 / 1291 |
| B1, tuned rule | 1098 / 807 | 1309 / 497 | 1108 / 776 |
| **SAC (primary)** | **1136 / 772** | **1378 / 565** | **1177 / 677** |
| DQN | 1138 / 802 | 1373 / 500 | 1156 / 741 |
| PPO | 1145 / 728 | 1389 / 626 | 1164 / 669 |

SAC against constant flow: delivery -1.3 % / +2.4 % / +1.0 %, guard hours -42 % / -31 % / -48 %.

SAC against the tuned rule B1, using the pre-declared test (delivery at least equal AND guard hours at most equal):
- **Regime 0: beats B1** (+38 kWh, -35 h).
- **Regime 1: does NOT beat B1** (+69 kWh but +68 h; a trade-off).
- **Regime 2: beats B1** (+69 kWh, -99 h).

## What this does and does not show
- The gain over the rule is mainly **delivery**; the guard-hour advantage is small (35 and 99 h) or negative.
- PPO cuts more guard hours than SAC in regimes 0 and 2. SAC stays primary because it was chosen on 2020-21 by the
  pre-declared rule; the final years are not used to re-pick.
- DQN also beats B1 in regimes 0 and 2 and misses it in regime 1 by 3 h.
- The choice of SAC is weak: all 45 runs passed the gate, and seed-to-seed spread is larger than the gaps between
  algorithms (`results_o3c/benchmark_summary.csv`). The deployed policy is the best seed picked on 2020-21.
- Learning is noisy and not clearly converged at 300k steps (`reports/figures/learning_curves.png`).
- The "top" stack anchor removes almost all of the B0-to-B1 advantage in regime 0: results depend on where the
  capsules sit.

## Against the plain water tank (no PCM), 2022-23
Plain tank = water-only twin at constant 0.030 kg/s. Added after the final run; it changed no controller.

| SAC minus plain tank | Regime 0 | Regime 1 | Regime 2 |
|---|---|---|---|
| Delivered energy [kWh/yr] | **+123** | **+172** | **+147** |
| Overheat-guard hours [h/yr] | +289 (worse) | +342 (worse) | +300 (worse) |

All three SAC controllers deliver more than the plain tank; **none has fewer overheat-guard hours than the plain
tank**. PCM at constant flow is +860 / +600 / +914 guard hours, so SAC removes much of the extra but not all.

## Forecast (post-hoc, 2020-21)
The policy sees a smart-persistence forecast of irradiance 1-3 h ahead (current clear-sky index x clear-sky
irradiance), never the true future.

| RMSE, daylight [W/m2] | 1 h | 2 h | 3 h |
|---|---|---|---|
| Smart persistence, range over regimes | 37-40 | 54-58 | 68-73 |
| Plain persistence, range over regimes | 138-147 | 257-275 | 353-380 |

Mean daylight irradiance is 427-458 W/m2. The 1 h figure is slightly optimistic, because the clear-sky index uses
the irradiance of the hour being controlled.

| SAC guard hours / yr | R0 | R1 | R2 |
|---|---|---|---|
| forecast inputs as trained | 577 | 552 | 608 |
| forecast inputs set to zero | 1367 | 775 | 1226 |
| true future instead of forecast | 575 | 560 | 609 |

The policy depends on these inputs, and a perfect forecast would add almost nothing. Setting them to zero is a
broken-input test, not a retrained no-forecast controller.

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

## Where things are
| What | Where |
|---|---|
| Per-regime results and SAC policy | `regime0/`, `regime1/`, `regime2/` |
| Figures and dashboard | `reports/figures/`, `reports/dashboard.html` |
| Interface for Objective 4 | `reports/O4_HANDOFF.md` |
| Progress log | `reports/PROGRESS_LOG.md` |
| Method and limits | `../docs/METHOD.md` |
