# Objective 3, Uttarakhand: findings (100 L plant at 175 L/day)

Plan: `docs/O3_COMMON100L_PLAN.md` (revision 2). Log of every step, fix and deviation: `docs/PROGRESS_COMMON100L.md`.
Every number below comes from a file under `results/common100L_2a12f61b697e/`; `scripts/report.py` rebuilds the tables in `report/`.
All results are simulator results: they come from Objective 2's frozen kernel (commit 6f86781) and have not been validated against a
real tank.

## 1. What was asked

Can a supervisory controller that decides each hour whether the collector loop may charge the tank do better than always
charging (B0)? The plant is the one O2 installed: a 100 L tank, 2.0 m² collector, 175 L/day demand, PCM in regimes 0-2 and
water only in regime 3. "Better" means fewer hours of the overheat shield (water 72 / 75 °C, PCM 62 / 65 °C) while keeping
at least 95 % of B0's annual 45 °C delivery, B0's hygiene share and the evening-window delivery. The pre-registered rule
(L13, SHA-256 8dbae6ad...) also requires that the cut clears the O3 uncertainty band.

## 2. Headline results

1. **Selected policy: B0 (always charge) in all four regimes.** None of the 20 DRL candidates (PPO, DQN, SAC and RecurrentPPO
   specialists, plus one shared DQN, 5 seeds each) cleared the shield band on validation (`l15/selection.csv`). The best was the
   regime-0 DQN: a median cut of 143 h/yr, 95 % interval 107-185 h, against a band of 248 h.
2. **Why DRL learned B0: the registered reward ranks B0 highest.** On the validation years B0 earns more registered return than
   the tuned rules: 10609 vs 10258 for B1 in regime 0, 10143 vs 9747 in regime 1, 10271 vs 9959 in regime 2
   (`l14/stage1_reward_check.csv`). Delivery enters the reward three times (delivery, unmet demand, evening window), so B1's
   ~56 kWh/yr delivery loss costs more than its ~450 shield-hour cut earns at the registered λ (0.58-0.67 per hour). The
   agents optimised the objective they were given; the objective put too little value on shield hours.
3. **The simple rules show what is possible.** On the one-shot test (2006-2010) the forecast rule B2 cuts shield hours by
   99 / 81 / 88 % at 95.5-96.1 % delivery, as shown below. Hygiene is unchanged, and there are no hard-limit hours.
4. **Exploratory arm A1 (λ ×3.5-4.5, i.e. 2.03 / 3.01 / 2.21, registered before training): DRL then learns the trade-off in regime 0 only.** On the test,
   the A1 DQN cuts 727 of B0's 832 shield h/yr, but delivers 94.8 % of B0. That is just under the 95 % rule, which it met on
   validation (95.7 %), and it falls short in 5 of 5 test years (94.2-95.9 %). In regimes 1-2 it stays close to B0.
5. **Safety held everywhere.** No hard-limit hours occurred in any of the 285 test, 114 report-year, 660 stress and 120
   member-point runs. MATLAB M3 confirms this independently, with the energy balance closed in every record (largest error
   9e-10 kWh).

## 3. One-shot test, 2006-2010

Run o3test_e14092fc3f75, 18.75 s step, fully solid start, mean of 5 years (`report/test_controllers.csv`).

| Regime | Controller | 45 °C delivery, kWh/yr | vs B0 | Shield h/yr | Cut vs B0 |
|---|---|---|---|---|---|
| 0 | **B0 (selected)** | 1389 | 100 % | 832 | - |
| 0 | B1 reactive rule | 1333 | 96.0 % | 80 | 752 |
| 0 | B2 forecast rule | 1327 | 95.6 % | 9 | 822 |
| 0 | B3 MPC | 1377 | 99.1 % | 610 | 222 |
| 0 | A1 DQN (exploratory) | 1317 | **94.8 %** | 104 | 727 |
| 0 | near-oracle, shield objective | 1355 | 97.6 % | 7 | 825 |
| 1 | **B0 (selected)** | 1473 | 100 % | 725 | - |
| 1 | B2 forecast rule | 1408 | 95.5 % | 136 | 589 |
| 1 | B3 MPC | 1464 | 99.4 % | 614 | 111 |
| 1 | A1 DQN (exploratory) | 1470 | 99.8 % | 721 | 4 |
| 1 | near-oracle, shield objective | 1433 | 97.3 % | 175 | 550 |
| 2 | **B0 (selected)** | 1553 | 100 % | 722 | - |
| 2 | B2 forecast rule | 1493 | 96.1 % | 87 | 635 |
| 2 | B3 MPC | 1542 | 99.2 % | 506 | 216 |
| 2 | A1 DQN (exploratory) | 1547 | 99.6 % | 627 | 95 |
| 2 | near-oracle, shield objective | 1525 | 98.2 % | 5 | 717 |
| 3 | **B0 (selected)** | 1634 | 100 % | 6 | - |
| 3 | B2 forecast rule | 1627 | 99.6 % | 0 | 6 |

- **No delivery headroom.** The delivery near-oracle beats B0 by less than 0.3 kWh/yr in every regime (H2,
  `report/h2_headroom.csv`), because bypassing the collector never adds energy in this kernel. The only lever is fewer
  shield hours, which cost some delivery.
- **The near-oracle's ceiling.** With perfect weather it removes almost all shield hours at 97-98 % delivery. That leaves
  about 2 % of delivery that a better forecast-based controller could still recover over B2.
- **Starting state.** It makes no difference to the annual numbers: fully solid, partly charged and fully liquid starts give
  the same cut to 0.1 h (`report/test_controllers_by_reset.csv`).
- **The report years 2024-2025** (project-exposed, `report/report_years_controllers.csv`) show the same ranking. B2 cuts
  677 / 439 / 466 h at 96.0-96.8 % delivery; A1 regime 0 cuts 579 h at 96.0 %.

## 4. Training and selection

| Stage | Runs | Result |
|---|---|---|
| Benchmark | 4 algorithms, 50k steps | Budget 300k steps for all (pre-registered timing rule) |
| Stage 1, regimes 1 and 3 | 40 | No algorithm "clearly worse": all keep ≥95 % delivery; median cuts 0-46 h |
| Stage 2, regimes 0 and 2 | 40 | DQN best (143 / 25 h); PPO, SAC and RecurrentPPO 0.1-25 h |
| Sharing B (one shared DQN) | 5 | 0.3-11 h; not better than the specialists |
| Forecast value (DQN, none / smart / anen / perfect, 3 seeds) | 36 | Differences smaller than the seed spread: not resolvable |
| A1 exploratory DQN | 15 | Regime 0 clears the band on validation (653 h, interval 507-771 h); regimes 1-2 do not |

## 5. Robustness

These are stress cases on the validation years 2020-2021 (`report/stress_summary.csv`). There were no hard-limit hours in any
case.

- **The rules degrade gracefully.**
  - Forecast error up to 50 %, ±20 % forecast bias, a forecast outage, sensor noise and delay, a power-loss restart, and
    demand from 100 to 200 L/day all keep B1 and B2 well below B0's shield hours.
  - A dead pyranometer returns every controller to B0 behaviour.
  - A stuck pyranometer loses about 60 % of the cut.
- **The A1 policy is fragile out of distribution.** With mains water 4 K colder or 2 K warmer, mains at 30 °C, or no forecast,
  the deployed OOD guard (|z| > 6) hands every hour to B0. The policy stays safe but loses its whole benefit. A −20 % forecast
  bias roughly triples its shield hours (129 → 421 h).
- **Other locations.** At the 8 member points of each regime (2016-2019, never trained on, `l16/stress_members.csv`), the
  ranking holds: B2 cuts 82-98 % in regimes 0-2 at 95.5-96.4 %, and A1 cuts 83 % in regime 0 at 95.8 %.

## 6. Independent checks

| Check | Result |
|---|---|
| L10 equivalence with O2's kernel | Bit-exact (1e-9) over 8760 h, every regime, both time steps and all reset states |
| M2 (MATLAB from hourly records, 12 runs) | PASS: numbers to 5e-15, hygiene identical, balance closed to 4e-11 % |
| M3 (MATLAB, 273 test and stress records) | PASS: zero hard-limit hours, energy closed to 5e-11 % of collector gain |
| Tests | 82 pass (`python -m pytest -q`) |

Figures: `m2_matlab/figures/`, `m3_matlab/figures/` (test days with the AnEn 1-h forecast band; edge cases with the B0
fallback hours), `report/plots/`.

## 7. Limits and deviations, stated plainly

- **Exploratory, not confirmatory.** A1 was registered after stage 1 had shown the reward problem, though before any A1
  training. It is reported apart and never replaces the B0 decision. On the test it misses the 95 % rule.
- **Deviations from the plan**, all logged with a reason in the progress log, none changing a registered weight or rule:
  - The first B2 grid was redefined relative to B1.
  - The forecast-value runs were retrained with per-mode scalers after the AnEn scaler sent every hour to the OOD fallback.
  - Several scripts were fixed before use: a sharing-B start-up crash, a syntax error in `l16_test.py` found before the lock,
    and the M2 checker's day grouping.
- **Test-year exposure.** 2006-2010 had been used before, by O2 (twice) and by the old 50 L O3, so the test is not project-blind
  (written into the lock).
- **Reproducibility.** The lock records commit 10726ff, but the rebuild ran from the uncommitted working tree on top of it. It
  reproduces only once that tree is committed.
- **Seed spread is large.** For example, the regime-0 DQN cuts 0-602 h across seeds. Five seeds are enough for the selection
  rule but not to rank algorithms finely.
- **The open O2 items still apply.** These are the unsourced collector area basis and F_R values, and PCM picks at the 40 %
  bound.

## 8. What this means for the project

On this plant the useful decision is a simple one. Let the loop charge unless the tank is hot and the next hours are sunny. A
two-threshold rule with a 1-3 h forecast (B2) removes 80-99 % of overheat-shield hours for about 4-4.5 % of annual delivery,
holds hygiene, and is robust to forecast and sensor faults.

Learned controllers add nothing here unless the objective puts much more weight on shield hours than the pre-registered one
did. Even then, only in the hottest regime did DRL approach the rule, and it did so less reliably.

A follow-up that wants DRL to compete should:
- register the shield weight against B1's trade-off from the start,
- give DQN more than 300k steps and more seeds, and
- train with mains-temperature randomisation wide enough that the OOD guard does not switch it off.
