# Objective 3 Uttarakhand - progress log (100 L plant at 175 L/day)

Plan: `docs/O3_COMMON100L_PLAN.md` (revision 2). Code: `uttarakhand/` (the 50 L O3 is archived in `uttarakhand/legacy_50L/`). Tests: `cd uttarakhand && python -m pytest -q`.
Any deletion of an O3 lock must be logged here (plan 7.5).

## 2026-11-23 - revision 1 (100 L/day O2, commit 2876f8c)

- Plan written; D1-D8 accepted. L10 started on the 100 L/day snapshot (water-only in every regime), then paused.

## 2026-11-24 - re-based on the 175 L/day O2 (branch uttarakhand-o2-175L, commit 6f86781)

- O2 was redone at 175 L/day: PCM in regimes 0-2, water-only in regime 3, report / test step 18.75 s, plant hash 2a12f61b697e
  (now covers the demand profile). The 100 L/day snapshot was replaced; no O3 result had been produced on it, and no O3 lock
  existed, so nothing is lost or re-used.
- Not done here (it is an O2 action): `REBUILD_175L.md` says the guide's approval of the 175 L/day choice "is to be recorded here
  when given". O3 runs on the 175 L/day contract regardless of the O2 branch being merged, because the snapshot pins the commit.

### L10 - gate G5: PASSED

| Check | Result |
|---|---|
| Snapshot | 164 files, byte-exact to `6f86781`, re-hashed by the tests |
| Contract | `obj3_contract_v3.0_uttarakhand_100L_d175_2026-11-23`, SHA-256 b1fee996...; 27 fail-closed checks pass (provenance, installed design vs O2 selection, plant hash, 45 C, flow, 100 L, 175 L/day, 150 / 18.75 s) |
| Equivalence, 8760 h, all regimes, 150 s and 18.75 s | equal to O2's run_case to 1e-9 (incl. PCM temperature, melt fraction, PCM heat, water and PCM shield hours, final node state) |
| Same, three reset states / bottom and top anchor / water-only twin / bypass mask / 50 C / overrides | equal to 1e-9 |
| Example (regime 0, 2017, 150 s, B0) | water-shield 128.6 h, PCM-shield 663.9 h, residual 6e-12 % |
| Shield | 4 adversarial action patterns from a 65 C fully liquid start: 0 hard-limit hours in every regime |
| Sensor monitor | 9 fault codes tested; fail-safe to B0 and logged; no false alarm on clean weather years |
| Metrics | annual / window delivery, shield hours and hygiene equal O2's |
| Finding | regime 2's radial layout puts 19 capsules in every node: the stack anchor has no effect there (D9) |


### Layout change (2026-11-24)

- The 50 L Objective 3 (app, o3/, its O2 snapshot, configs, contracts, data, results incl. its o3_test.lock, scripts, tests, docs)
  moved unchanged (git mv) to `uttarakhand/legacy_50L/`; the rebuild moved from `uttarakhand/common100L/` to `uttarakhand/`.
  The hub page shows the archived 50 L dashboard until L16. Results of the rebuild: `uttarakhand/results/common100L_2a12f61b697e/`.

### L11 - baselines, near-oracle, MPC, H2, O3 band (gate G6): PASSED

Validation 2020-2021, 18.75 s, fully_solid (`report/validation_controllers.csv`, `report/h2_headroom.csv`):

| Regime | B0 delivery kWh/yr | B0 shield h/yr | H2 delivery (oracle_del - B0) | H2 shield cut (oracle_shield, delivery kept) | O3 band: shield h / delivery kWh / hygiene |
|---|---|---|---|---|---|
| 0 | 1366 | 758 | +0.13 kWh | 749 h (97.6 %) | 248 / 58 / 0.0034 |
| 1 | 1448 | 613 | +0.27 kWh | 457 h (97.5 %) | 153 / 29 / 0.0029 |
| 2 | 1535 | 658 | +0.19 kWh | 656 h (98.3 %) | 165 / 23 / 0.0031 |
| 3 | 1615 | 6 | +0.00 kWh | 6 h (100.0 %) | 18 / 3 / 0.0018 |

- No delivery headroom anywhere (bypass never adds energy in this kernel): the only lever is fewer shield hours.
- Regime 3: B0 has 6.5 shield h/yr, below its 17.7 h band: DRL is not justified there by the plan's own H2 rule; it still runs in
  stage 1 because the pre-registration says so, and B0 is expected to stay its policy.
- Tuned rules (tuning rule in configs; B1 and B2 select files): B2 reaches 15 / 95 / 59 / 0 shield h at 95.5 / 95.8 / 96.1 /
  99.6 % delivery; the MPC (delivery floor 0.99) cuts less (171 / 82 / 201 / 6 h) at 99.1-100 % delivery.
- Zero hard-limit hours for every baseline, oracle and MPC run; B0 reproduces O2's run_case (tests).
- Correction before any test-year use: the first B2 grid used absolute pre-emption thresholds that sat above the tuned B1, so
  B2 == B1; the grid was redefined relative to B1 (1-3 K below) and B2 / final / band rerun. The B1 grid rows carry the config
  hash from before that config edit.
- Memory: Windows commit limit (page file) allows ~6-8 simulation workers; runs use 5-6 workers.

### L12 - forecaster (gate G9): PASSED

- NASA POWER PS fetched for 92 point-years (data/weather_supp_ps/, ps_inventory.csv, 0 missing hours; O2 files untouched).
- Tuning (CRPS h1-6, 2020-2021, archive 2016-2019): K = 50, w = 0.25 (K at the top of the grid, reported; the weather
  group lowers CRPS at every K). Final archive 2016-2023, leave-one-year-out.
- F4 release (anen_release_F4.csv): horizons 3-6 h released in regimes 0-1, 2-6 h in regime 2, 1-6 h in regime 3; the 1 h
  forecast stays smart persistence in regimes 0-2; D+1 is not released anywhere (fallback: smart persistence / held Kc).
- F5 scores, PIT and coverage: l12/anen_scores.csv, anen_pit.csv.

### L13 - pre-registration: DONE (before any training)

- l13/preregistration.json, SHA-256 in preregistration.sha256 (8dbae6ad...). Reward weights w_d 1, w_u 0.5, w_r 0.5, w_c 0.05,
  w_b 0.1; lam = break-even rate 0.58 / 0.67 / 0.63 / 40.8 per shield hour; acceptance R12, selection rule, deployment
  (monitor + OOD |z|>6 -> B0), budget rule, algorithms, seeds 0-4.
- Fix after registration (code, not weights): nominal environment episodes now use the evaluation seed for the draw-forecast
  error, so the environment and the evaluation path see the same observation (tests/test_c_drl.py checks it).
- torch and conda numpy both ship libiomp5md.dll: KMP_DUPLICATE_LIB_OK=TRUE with one torch thread; same-seed determinism checked.

### L14 - algorithm benchmark (in progress)

- Timing benchmark (50,000 steps, regime 1): steady PPO ~600, DQN ~180, SAC ~70, RecurrentPPO ~60 steps/s (the RecurrentPPO run
  lost ~22 h to the laptop sleeping; the queue now asks Windows to stay awake while it runs). Projected stage 1 at 600k: 11.2 h
  wall > 10 h, so by the pre-registered rule the budget is 300k steps for every algorithm (l14/budget_decision.json).

### L14 stage 1 (2026-11-27 to 2026-11-29): DONE, 40 / 40 runs, 0 failed

- Regimes 1 and 3 x PPO, DQN, SAC, RecurrentPPO x seeds 0-4, 300k steps, AnEn forecast. ~33 h were lost to the laptop sleeping
  (lid / forced sleep, despite the keep-awake request); awake compute was ~2.8 h.
- Validation 2020-2021 (18.75 s, fully_solid, deployed): zero hard-limit hours in every run. Median shield cut vs B0, regime 1:
  DQN 46 h, RecurrentPPO 2 h, PPO 0.2 h, SAC 0 h (B1 cuts 449 h); regime 3: <= 0.1 h (B0 has 6.5 h). Median delivery 98.8-100 % of B0.
  Most checkpoints act as B0 (always enable).
- Stage-2 rule (pre-registered: clearly worse = median cut below B1's AND failing the 95 % delivery rule): every algorithm passes
  the delivery rule, so none is clearly worse; all four go to stage 2 (regimes 0 and 2).
- Why the agents learn B0: under the pre-registered reward B0 has the highest return in every PCM regime (validation, per year,
  l14/stage1_reward_check.csv): regime 0 B0 10609 vs B1 10258 vs B2 10227; regime 1 10143 / 9747 / 9742; regime 2 10271 / 9959 / 9951.
  Delivery is counted three times (r_del, r_unmet, r_window: ~12 reward per kWh), so B1's 56 kWh/yr loss costs ~-400 while its
  449 shield-h cut earns only +300 at lam 0.67. The agents optimise the registered objective correctly; the registered lam (break-even
  against a 5 % delivery loss counted once) is too small to make shield cuts worth their delivery cost. Not changed: the weights are
  pre-registered.

### L14 stage 2 (2026-11-29): DONE, 40 / 40 runs, 0 failed (~2.6 h)

- Regimes 0 and 2, all four algorithms (none clearly worse). Zero hard-limit hours in every run. Median validation shield cut vs
  B0 (B1 cuts 711 / 545 h): regime 0 DQN 143, RecurrentPPO 25, SAC 13, PPO 8 h; regime 2 DQN 25, PPO 12, SAC 0.9,
  RecurrentPPO 0.1 h; median delivery 98.7-99.8 % of B0.
- A1 algorithm rule (median cut over regimes 0-2): DQN 59.7 h, PPO 7.8, RecurrentPPO 2.3, SAC 0.9 -> DQN (l14/algorithm_choice.json);
  DQN is also used for the sharing-B and forecast-value runs.

### L14 A1, forecast-value and sharing-B runs (2026-11-29)

- A1 (DQN, lam_A1, 15 runs, 0 failed), training-time validation, median cut / median delivery vs B0: regime 0 677 h / 95.7 %,
  regime 1 142 h / 99.3 %, regime 2 288 h / 99.2 % (main DQN: 143 / 46 / 25 h). L15 scores it formally.
- Forecast-value runs, first attempt (36 runs) SUPERSEDED, moved to l14/_superseded/fc_*_anen_scaler (kept, not used): the
  observation scaler was the registered AnEn one; fc_valid is ~constant under AnEn (tiny std), so in none / smart / perfect mode it
  sits at |z| 3000-6500: the deployed OOD guard replaced all 8760 h with B0 (every checkpoint scored exactly as B0) and training
  saw a huge constant input. Fix: per-mode scalers l13/normalisation_r<k>_<mode>.json (B0, train years, same mode; the registered
  AnEn files untouched; l13_prereg.py stats_modes); load_norm / UKEnv / SB3Controller take the forecast mode. With them the OOD
  rate under B0 equals AnEn's (97 h regime 0, 1 h regime 3, from the hygiene and draw fields). The 36 runs are retrained.
- Sharing-B first attempt failed at start (MultiRegimeEnv set gym's read-only np_random_seed); fixed and rerun: 5 / 5 done.
- Forecast-value runs retrained with the per-mode scalers (36 / 36 done; l14/forecast_value_dqn.csv, seeds 0-2, training-time
  validation). Median shield cut vs B0, anen / none / smart / perfect: regime 0 151 / 104 / 142 / 118 h; regime 1 60 / 52 / 100 /
  126 h; regime 2 25 / 5 / 59 / 69 h; regime 3 < 0.3 h in every mode. Seed spread (max cut 135-602 h) is far larger than the
  differences between modes: under the registered reward the value of forecast quality is not resolvable with 3 seeds.

### L15 - selection (2026-11-29): DONE

- Evaluate: 119 candidate seeds as deployed (main x 4 algorithms, sharing-B DQN, xA1 DQN, B0), 2020-2021, 18.75 s, fully_solid.
  First attempt died with a MemoryError (6 workers each loading torch, ~4.7 GB commit free with pyrefly holding 2.9 GB);
  evaluation is now cached per seed (l15/eval_cache) and runs with 4 workers.
- CONFIRMATORY result (l15/selection.csv, selection_plan.json): no candidate clears the O3 shield band in any regime; B0 stays
  the policy in all four regimes (plan 8.5). Best: main DQN regime 0, median cut 143 h, 95 % interval 107-185 h < band 248 h;
  regime 1 sharing-B DQN 11 h (band 153); regime 2 main DQN 25 h (band 165); regime 3 <= 0.1 h (band 18). No refit (empty plan).
- EXPLORATORY A1 (l15/exploratory_plan.json): regime 0 CLEARS the band: median cut 653 h, median seed 0 interval 507-771 h > 248 h,
  95.7 % delivery, hygiene equal to B0; regime 1 72 h (median seed's interval 1.7-3.7 h) and regime 2 61 h (37-90 h): below.
- Note on the rule: with 4 accepted seeds the "median seed" is the accepted seed closest to the median cut; in A1 regime 1 two
  seeds were equally close (seed 1 taken). Neither alternative would clear the band (seed 4: 142 h < 153 h).
- Release: l15/selection_record.json, fingerprint e14092fc...: B0 in every regime; exploratory A1 DQN models for regimes 0-2
  (hash-pinned) run in the one-shot test as separate columns.

### L16 - one-shot test (started 2026-11-29 00:58 UTC)

- Preflight before the lock (scratchpad, validation year 2020 substituted, lock stubbed): every controller kind of the 285 test
  jobs ran (B0, B1, B2, exploreA1_DQN, B3, both near-oracles, three resets), 0 hard-limit hours; full suite 82 passed.
- Hardening before the lock: per-job result files (l16/test_jobs/) and --resume-run, which only continues the SAME locked run
  (same run id, fingerprint and input manifest) and refuses once test_2006_2010.csv exists; 4 workers (page file).
- Lock: results/common100L_2a12f61b697e/o3_test.lock, run o3test_e14092fc3f75, fingerprint e14092fc..., input manifest 906499ca...
  The lock's code_commit is 10726ff (HEAD); the rebuild runs from the uncommitted working tree on top of it (nothing is
  committed yet), so the commit alone does not reproduce the run.
- Done in one pass, no resume needed: 285 / 285 test jobs (l16/test_2006_2010.csv), then report years 114 / 114
  (l16/report_2024_2025.csv), estimator calibration, stress 660 runs + 120 member-point runs (l16/stress.csv, stress_members.csv).
  0 hard-limit hours in every row. Results: docs/FINDINGS_COMMON100L.md.

### M2 / M3 (2026-11-29): PASS

- m2_export.py picked the exploratory candidate and built a 'rall' path for it; fixed (confirmatory candidates only, folder per tag).
- M2 first run: FAIL on hygiene only (numbers 12 / 12, balance 12 / 12): the MATLAB checker grouped days by IST local_date
  (366 partial days) while O2's hygiene, which O3 reuses, groups its kernel's hourly frame by hour_index // 24 (365 days). The
  checker was corrected to O2's definition (the Python numbers did not change): PASS 12 / 12, largest relative difference 5e-15.
- M3: PASS, 273 / 273 test and stress records with zero hard-limit hours and energy closed (largest 9e-10 kWh, 5e-11 %).
- report.py: test-by-reset table fixed (B0 matched on regime and reset).

### Exploratory addendum A1 (registered 2026-11-29, before any A1 training)

- Decision (user): keep the confirmatory path on the frozen pre-registration AND add one clearly labelled exploratory arm.
- l13/addendum_A1.json, SHA-256 72ae4c68... (scripts/l13_addendum.py). Only lam changes: lam_A1 = 2 x the training-year
  (2016-2019, 150 s) break-even rate at which B1 and B0 earn the same registered return: regime 0 2.03 (registered 0.58),
  regime 1 3.01 (0.67), regime 2 2.21 (0.63); regime 3 excluded (no H2 headroom). Everything else as registered. One algorithm
  (largest median validation shield cut over main runs in regimes 0-2; ties -> PPO), tag xA1, no refit. L15 reports it apart
  (l15/exploratory_plan.json, never in the selection plan); its median accepted seed runs inside the same one-shot L16 test,
  in a separate labelled column (exploreA1_*). Code: UKEnv(weights_override), l14_train --addendum, l14_queue addendum,
  tests/test_c_drl.py checks the hash lock and that only lam differs.
- Found and fixed before L16 (never run): scripts/l16_test.py had a literal newline inside the manifest f-string (SyntaxError).
