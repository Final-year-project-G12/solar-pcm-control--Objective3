# Objective 3 (common plant) - progress log

New code: `o3c/`, tests `tests_o3c/`, results `results_o3c/`. The pre-rebuild `o3/`, `scripts/`, `results/` are
untouched (nothing deleted; see "Old code" below). Nothing committed or pushed.

## Done
1. `c24_check_o3_environment_contract.py`: **33 passed, 0 failed**. Contract hash and hardware hash re-checked on every load.
2. Stepper (`o3c/plant.py`): calls O2's unchanged compiled kernel one hour at a time, carrying node temperatures and node
   PCM enthalpies. Matches O2's annual simulator to ~1e-11 kWh (all regimes).
3. Acceptance tests: `tests_o3c` 18 passed. Baseline (0.030 kg/s) at 37.5 s, three anchors, 2020-21 reproduces the
   contract's select-year gains (129.52 / 117.20 / 120.10 kWh/yr) to ~1e-11 and is within the core band of the sealed
   137.3 / 122.4 / 134.0. Hours over limit 0; closure residual 4e-11 %.
4. H2 headroom (`headroom_rules.csv`): flow has real authority over guard (shield) hours; a rule that drops to
   0.010 kg/s when the top node is hot roughly halves them for a few % less delivery.

## Results (added after the benchmark)
5. Near-oracle headroom: guard hours can fall ~52-58 % at ~99-101 % delivery (restricted 3-block daily search, not a bound).
6. B1 tuned on 2020-21; re-tuning over all three anchors (`b1a.py`) chose identical settings.
7. Benchmark: 45/45 runs finished, all passed the 95 % delivery / zero over-limit gate. SAC chosen by the pre-declared
   rule (mean guard cut 42 % vs DQN 39 %, PPO 34 %; within seed spread).
8. Before pre-registration: added a `beats_B1` column and a `ghi_lag_1h` stress case to `evaluate.py`.
9. Pre-registration 2026-12-03T15:03Z, then 2022-23 run once. SAC beats B1 in regimes 0 and 2, not in regime 1.
10. Fault stress: no over-limit time; a dead irradiance sensor removes the benefit (fallback B1).
11. Figures, `dashboard.html`, `o3c/README.md`, `O4_HANDOFF.md` written. 18 tests passed after training.

12. (2026-12-04) Post-hoc plain-tank comparison (`plain_tank.py`): SAC delivers +123 / +172 / +147 kWh over the water-only
    tank, with +289 / +342 / +300 more guard hours. New portal (`portal.py`), numpy export of the three SAC actors.

## Decisions / deviations
- Action = flow only (user instruction). The contract's charge/discharge/bypass "hybrid" and the unified plan's
  ENABLE/BYPASS with frozen flow are therefore NOT used.
- The sealed 137.3/122.4/134.0 were measured on 2006-2010, which must never be loaded; reproduction is done on 2020-21
  against the contract's own select-year values, then compared with the sealed values by the core band.
- Unified plan names 2006-2010 as O3 test; superseded by the user's roles: final report = 2022-2023.
- Reward (`o3c/reward.py`): (E_del45 - 0.10 kWh x shield_hours) / water-twin mean hourly delivery - 100 x over-limit hours.
- Control step 1 h; physics substep 150 s for training (search), 37.5 s for confirmation.
- Recurrent PPO (named in the unified plan) is not part of this benchmark: the brief asks DQN / PPO / SAC.
- Forecast in the observation = smart persistence on the clear-sky index (never the true future).

## Model caveats that bound every result
- Collector F_R does not depend on flow, so "lower flow is better" behaviour is partly a model artefact.
- F_R*tau-alpha and F_R*U_L were not re-fitted for 2.0 m2. Flow 0.030 was frozen in O2, not optimised.
- 2020-21 chose the O2 design and are also used here to choose controllers: validation gains are optimistic.

## Old code (proposal only - nothing deleted)
- Archive (describes the retired 2.5 m2 / 300 L plant): `o3/`, `scripts/`, `contracts/`, `results/`, `tests/`, `docs/`.
- Reusable ideas already re-implemented in `o3c/`: smart-persistence forecast, lexicographic checkpoint rule.
- `objective4_software_in_loop/` depends on the old controller and must be rebuilt on the new one.
