# Objective 3 - Uttarakhand: implementation plan on the 100 L plant at 175 L/day

Plan source: "Unified Objective 2 + Objective 3 Rebuild Plan", Revision 13 (20 November 2026), Part C (levels L10-L16),
checkpoints M2 and M3, rules R3, R8, R9, R11-R18 and R20. This file applies that plan to Uttarakhand only.

**Revision 2 (24 November 2026): re-based on the 175 L/day Objective 2.** Objective 2 was redone at 175 L/day on branch
`uttarakhand-o2-175L` (`Objective---2`, commits `42c6c9f` to `6f86781`, decision record `docs/REBUILD_175L.md`, hand-off
`docs/08_OBJECTIVE3_HANDOFF_175L.md`). That supersedes the 100 L/day O2 (`2876f8c`, water-only everywhere) on which revision 1
of this plan was written. The O3 code now lives directly in `uttarakhand/` and snapshots `6f86781`; the 50 L O3 is archived in
`uttarakhand/legacy_50L/` (the tank is
still 100 L). Where the plan leaves a choice open, this file gives a recommendation and marks it **DECIDE**.

---

## 1. Starting point

### 1.1 What Objective 2 handed over

Contract: `Objective---2/objective2-uttarakhand/results/obj3_environment_contract_uttarakhand_100L_d175.json`
(`contract_version` `obj3_contract_v3.0_uttarakhand_100L_d175_2026-11-23`, SHA-256 `b1fee996...`, plant hash `2a12f61b697e`,
which now covers the demand profile).

| Item | Value | Consequence for Objective 3 |
|---|---|---|
| Plant | 100 L tank, 2.0 m2 collector, **175 L/day** (100 L/day profile x 1.75), 10 nodes, flow fixed at 0.030 kg/s | every old O3 number (50 L / 300 L/day, and the 100 L/day revision 1) is legacy |
| Installed design | **PCM in regimes 0-2, water-only in regime 3** (table below) | regimes 0-2 have a real PCM store to manage; regime 3 is a hygiene and shield-hour problem |
| Service | 45 C primary; 50 C secondary for Uttarakhand only, never pooled | the reward, normalisation and acceptance use 45 C |
| Safety | shield in the kernel: water guard 72 C / hard 75 C, **PCM guard 62 C / hard 65 C (live in regimes 0-2)** | the PCM shield is now the binding one: O2 reports 664 PCM-shield hours vs 129 water-shield hours for regime 0, 2017 |
| Actions | ENABLE / BYPASS only; flow is not an action | same two actions as the old O3 |
| Time step | search 150 s; **report and test 18.75 s** (37.5 s fails the L3 halving gate at 175 L/day) | see D2 |
| Reset states | fully solid / partially charged (Tm) / fully liquid, water 30 C | all three are used in L11 and L13 |
| Year roles (R3) | train 2016-2019, validate 2020-2021, extra train 2022-2023 (allowed, O2 is frozen), report-only 2024-2025, O3's own one-shot test 2006-2010 | unchanged from revision 1 |
| Hygiene (R9), water-only tank, 2006-2010 | days with the top layer >= 60 C for >= 1 h: **69 / 57 / 55 / 20 %** (regimes 0-3), longest gaps **46 / 56 / 62 / 112 days** | the larger draw lowers hygiene; regime 3 is very poor under B0 |
| O2 band (g_window, kWh/yr) | 20.8 / 17.2 / 14.0 / 15.4 | for the PCM-vs-water verdict only; O3 measures its own band (D4) |
| Exposure | 2006-2010 was used by O2 twice (100 L/day test, 175 L/day confirmatory test) and by the OLD O3 test | must be disclosed in every O3 test report |
| Open items | collector area basis and F_R values have no source; no CFD on this plant; no hardware; all three PCM picks sit at the 40 % fraction bound | carried into the O3 limitations table |

| Regime | Installed design | PCM mass | O2 select g_window mean / worst anchor (kWh/yr) | capsule layout (10 nodes, centre anchor) |
|---|---|---|---|---|
| 0 | PureTemp 58, R 40 mm, 39.8 %, 140 capsules, staggered | 33.4 kg | +75.2 / +60.7 | 7 nodes x 20, moves with the anchor |
| 1 | PureTemp 58, R 40 mm, 39.8 %, 140 capsules, single-layer | 33.4 kg | +40.9 / +34.1 (weakest; 7 of 17 sensitivities lose the verdict) | 8 x 17 + 4, moves with the anchor |
| 2 | savE OM55, R 36.1 mm, 40.0 %, 190 capsules, radial | 35.0 kg | +71.3 / +71.3 | 19 in every node: the anchor changes nothing |
| 3 | water-only 100 L tank | - | (PureTemp 53 reference -0.5 / -2.9, not recommended) | - |

### 1.2 What changed in the Objective 2 code (checked file by file)

- **Physics is unchanged** between `2876f8c` and `6f86781`: only `configs/design_space.yaml` (report step 18.75 s),
  `configs/states/uttarakhand.yaml` (175 L/day), `data/demand/demand_profile_uttarakhand.csv` (x 1.75; the 100 L/day profile kept in
  `data/demand/legacy/`), `src/weather/roles.py` (the plant hash now also covers the demand profile) and the contract builder
  changed.
- **Test weather and member points:** unchanged from revision 1 (2006-2010 byte-identical to `uttarakhand/data/weather_test_2006_2010/`;
  two member points per regime for 2016-2019).
- **Gap:** the weather files hold GHI, clear-sky GHI, temperature, humidity and wind, but **no surface pressure** (D1).

### 1.3 What the old O3 code can keep

| Module | Keep / change |
|---|---|
| `o3/o2_bridge.py` | keep the design (call O2's `run_case`, capture kernel arguments, verify hashes); point it at the new snapshot and contract; the installed design per regime comes from the contract and is cross-checked against `g10_selection_r*.json` |
| `o3/stepper.py` | keep; re-prove the 1e-9 annual equivalence on the 175 L/day plant (PCM and water-only) at 150 s and 18.75 s |
| `o3/roles_o3.py` | rewrite the year roles and the lock (section 3, L10) |
| `o3/env.py`, `o3/env_ext.py` | new reward, 45 C, new observation (forecast vector, guard margin, sensor flags), demand forecast with error instead of the perfect next-hour draw (plan 8.6 code status) |
| `o3/controllers.py` | keep B0, B1, B2, random; add B3 MPC, the near-oracle and the sensor-fault fail-safe wrapper |
| `o3/evaluate.py`, `o3/night.py` | keep; add the hygiene metric, annual delivery at 45 C, the 50 C secondary and unmet demand |
| `o3/demand.py` | keep the stochastic demand; add the forecast-error model |
| `o3/live.py`, `app/` | update after the policy is frozen (L16), not before |
| scripts `m3`-`m13`, `g2_headroom.py` | reuse as templates; outputs go to the new results namespace |

---

## 2. Decisions to sign off before L10

| # | Question | Recommendation |
|---|---|---|
| D1 | The forecaster needs surface pressure; the weather files have none | **Fetch NASA POWER `PS` (hourly, same point, same request, UTC) for every medoid and member point-year 2006-2025 into a SEPARATE file set** (`data/weather_supp_ps/`) with its own inventory and hashes, so O2's hashed weather files stay untouched. If the fetch fails for a year, run the forecaster with the weather weight w = 0 (allowed by the F3 grid) and record it. |
| D2 | 150 s vs 18.75 s | Train at 150 s (about 5x cheaper per year: 3.6 s vs 19 s per PCM regime-year in the L10 tests); score checkpoints, select, test and report at 18.75 s. Gate: the stepper passes the 1e-9 equivalence at both steps (done, L10), and B0/B1 rank and the 95 % test give the same answer at 150 s and 18.75 s on the validation years. If not, train at 37.5 s and re-check. |
| D3 | Reward weights (plan 8.5 fixes the form, not the weights) | Pre-register before L14, from a written break-even analysis: w_d = 1 on 45 C annual delivery normalised by B0's mean hourly delivery; w_u from the same unit; w_r on evening retention (tau_hold at 45 C); w_c per pump on/off switch; w_b on bypass hours. Treat shield-hours as a **cost signal** (a Lagrangian / constrained-PPO multiplier or a pre-registered exchange rate), not as a huge penalty: the old dominance-rule w3 pushed every agent into the "never touch the guard" corner and cost 8-12 % of delivery. |
| D4 | The plan's "repeatability band" for O3 comparisons | O2's band (14.0-20.8 kWh/yr) measures PCM-vs-water gains and is too wide for a controller. Compute an **O3 band** with the same recipe (year scatter, 18.75 vs 9.375 s, 10 vs 20 nodes, member points, stack anchor, demand +-20 %, mains +-2 K) applied to the difference controller minus B0, for B1 and two fixed rule settings, before any DRL training. Freeze it in L11. |
| D5 | Model-sharing strategies A-D (plan 8.2) | Uttarakhand alone can run A (specialist per regime) and B (one policy for the state with regime context). C (pooled across states) and D (shared pre-training + per-regime fine-tune, the plan's primary deployment design R13) need the other states on the same common environment. Build the Uttarakhand side so it can join the pooled run, and report A and B here. |
| D6 | Hygiene (R9) | Guardrail: a controller may not lower the share of days >= 60 C for >= 1 h by more than the O3 band below B0. Because B0 itself reaches only 20 % in regime 3 (gaps up to 112 days), also evaluate a **scheduled hygiene cycle** (do not bypass on the first clear afternoon after N days without 60 C) as a constraint layer; report with and without it. |
| D7 | Budget and seeds | 5 seeds per algorithm (R12), the same environment-step budget for all four algorithms, fixed after the L14 timing benchmark (plan 14.3); 600k steps as the starting point (old O3). Cut the hyperparameter search before cutting seeds. |
| D9 | Stack anchor (where the capsule stack sits; O2 used bottom / centre / top) | Nominal **centre** (O2's single-anchor default) for training, selection and test; bottom and top as L13 robustness cases in regimes 0 and 1. In regime 2 the radial layout fills every node, so the anchor has no effect (checked in L10). |
| D8 | Acceptance metric | R12 says annual delivery >= 95 % of B0. Use **annual delivered energy at 45 C** for the gate, report evening-window delivery at 45 C beside it, and the 50 C values separately. The old O3 used window delivery at 50 C. |

---

## 3. Level by level

Each level lists the work, the files, and the gate that must pass before the next level starts. Outputs go to the namespace
`uttarakhand/results/common100L_2a12f61b697e/` (plan 7.5: keyed to the hardware hash, which now includes the demand).

### L10 - contract, stepper, safety layer (O3-0 to O3-2; gate G5) - DONE 2026-11-24

Code in `uttarakhand/` (`o3c/`), run with `cd uttarakhand && python -m pytest -q` (its own process: the
snapshot defines another top-level `src`). Status and gate numbers: `docs/PROGRESS_COMMON100L.md`.

1. **Archive the old O3** (plan 2.2): the whole 50 L O3 (app, `o3/`, its O2 snapshot, configs,
   contracts, data, results incl. `o3_test.lock`, scripts, tests, docs) moved unchanged (git mv) to `uttarakhand/legacy_50L/`; the
   rebuild lives directly in `uttarakhand/`. The hub page shows the archived dashboard until L16. The old policies are never deployed or fine-tuned (plan 2.3).
2. **O2 snapshot:** `scripts/c00_snapshot_o2.py` copies `objective2-uttarakhand` at `6f86781` byte-exact (164 files: src, configs,
   config.py, data/objective1, data/demand, weather point-years incl. members and 2006-2010, the contract, `wp6_band.csv`,
   `g10_selection_r*.json` and candidates, the O2 test / report CSVs, the O2 lock for its provenance hash) after checking the commit
   is checked out and clean; `tests/test_c_snapshot_contract.py` re-hashes it.
3. **Contract:** `o3c/bridge.verify_contract()` checks the contract's own SHA-256, every provenance hash, the installed design per
   regime against O2's frozen selection and the O3 config (PCM 0-2, water 3), the plant hash, 45 C, the fixed flow, 100 L,
   175 L/day and both time steps; it refuses to start on any mismatch (27 checks).
4. **Year roles and lock** (`o3c/roles.py`): as revision 1; lock `results/common100L_2a12f61b697e/o3_test.lock`; the exposure
   statement now names both O2 uses of 2006-2010.
5. **Equivalence** (O3-1): 8760 ENABLE steps equal O2's `run_case` to 1e-9 in every regime at 150 s and 18.75 s (node and PCM
   temperatures, melt fraction, PCM heat, delivery, shield hours water and PCM, final node state, residual < 0.1 %); also for the
   three reset states, the bottom / top anchors, the water-only twin, a random bypass mask, the 50 C target, and the initial-water,
   collector and mains overrides; clone replays identically.
6. **Safety and sensor layer** (O3-2, plan 8.4): `o3c/safety.py`: the action validator (integers 0/1 only), the plausibility /
   staleness monitor (GHI vs clear-sky, night GHI, stuck, range, missing, stale) and `SafeController`, which switches to the B0
   action and logs the event on any fault. The kernel shield stays the only actuator override. `o3c/metrics.py`: annual and
   evening-window delivery, unmet, shield hours (water + PCM), hard-limit hours, switches, and hygiene through O2's own
   `src.design.box.hygiene`.
7. **Gate G5 - passed:** equivalence in all four regimes at both steps; four adversarial action patterns (always enable, random,
   morning bypass then afternoon burst, chatter) from a hot, fully liquid start give zero hard-limit hours in every regime; the
   monitor raises no alarm on clean weather years; metrics equal O2's to 1e-9.

### L11 - baselines, near-oracle, MPC, H2 headroom, O3 band (O3-3, O3-4; gate G6)

1. **Baselines** on 2020-2021 at 18.75 s, every regime, three reset states:
   B0 always-enable (must reproduce O2's `run_case` numbers for the installed design); B1 reactive rule (threshold grid re-tuned on validation);
   B2 forecast-aware rule (smart persistence, later the L12 forecaster); B4 random-safe diagnostic.
2. **Near-oracle** (plan 0.1 item 1): per day, perfect weather and demand, ENABLE/BYPASS chosen by a beam search over hour blocks
   on copies of the real kernel state (node temperatures and, in regimes 0-2, the capsule-node enthalpies); labelled
   "near-oracle", not an optimum. It gives the upper bound for every metric.
3. **B3 MPC** (plan 0.1 item 2): every hour, roll the kernel forward 6-24 h under the forecast for a small family of plans
   (enable all; bypass blocks of 1-6 h starting now or later), apply the first action, re-plan next hour; same shield and same
   forecast inputs as the DRL agent. Fully specified in `o3/mpc.py` before it is run.
4. **H2 = near-oracle minus B0**, per regime, for annual delivery at 45 C, shield hours (water + PCM) and evening-window delivery.
   Expected: in regimes 0-2 there is room to trade afternoon PCM-shield hours against evening delivery (charge timing around the
   62 C PCM guard), most in regimes 0 and 2 (33-35 kg PCM, the largest O2 gains), least in regime 1 (a good stress case). In
   regime 3 bypass cannot add delivery; the goal is **fewer shield-hours at >= 95 % of B0 annual delivery, with hygiene not worse
   than B0 beyond the band** (plan 8.5). If H2 is inside the O3 band in a regime, DRL is not justified there and that is the
   honest result.
5. **O3 band** (D4) frozen in `results/common100L_2a12f61b697e/o3_band.csv`.
6. **Gate G6:** H2 stated in `docs/PROGRESS.md`; B0 reproduces O2; zero hard-limit hours for every baseline.

### L12 - forecaster (O3-8 forecast set; gate G9)

Plan section 10.3, identical in every state:

1. **Analog ensemble** on the clear-sky index Kc = GHI / GHI_clearsky (the stored NASA clear-sky column, never pvlib), per point:
   candidates within +-1 h of the hour and +-30 days of the day of year, clear-sky GHI > 50 W/m2 (> 20 W/m2 at t+h); predictors
   Kc at t, t-1, t-2 (weight 1) and a weather group (temperature, humidity, pressure, 3 h pressure change; weight w).
   Outputs: hourly Kc and GHI for t+1..t+6 (mean, 10/50/90 %) and one D+1 summary (mean Kc, daily GHI, 10-90 % width).
2. **Tuning:** K in {10, 20, 30, 50}, w in {0, 0.25, 0.5}; pick by mean CRPS over horizons 1-6 on 2020-2021 with the archive
   2016-2019 (medoid + member points). Then freeze K and w, and extend the archive to 2016-2023. 2006-2010 and 2024-2025 are never
   in the archive.
3. **Training forecasts are leave-one-year-out:** each training year is forecast from an archive without that year, so the agent
   learns with realistic error.
4. **Release rule F4:** an output goes to the policy only if its RMSE skill against smart persistence (hourly) or against the
   climatology-persistence mix (D+1) is > 0 on 2020-2021 with the lower bootstrap bound > 0; otherwise it is replaced by smart
   persistence and its validity flag is 0. The same fallback runs live when inputs are stale or the pyranometer fails.
5. **Scores** (F5) per regime, season and horizon: skill, rRMSE, MAE, bias, CRPS, 10-90 % coverage, PIT; per-regime strata
   (cloud arrival, clearing, multi-day cloud, cold periods).
6. **Demand forecast:** replace the perfect next-hour draw in `env_ext.py` with the scheduled profile plus injected timing and
   volume error (plan 8.6 code status, 10.3).
7. **Gate G9:** outputs released or replaced per F4; calibration and per-horizon scores written. The four-way value report
   (none / smart persistence / forecaster / perfect) is produced in L14.

### L13 - scenarios, domain randomisation, pre-registration (O3-5)

1. **Scenario buffer** from 2016-2019 (and 2022-2023 for the final refit only): three reset states plus random initial tank
   temperatures; leave-one-year-out forecasts; episode manifest hashed.
2. **Domain randomisation** (R16; ranges declared once in `configs/o3_config.yaml`, identical for every state): demand scale
   (0.57-1.15, i.e. 100-200 L/day, covering O2's d100 / d150 / d200 cases), mains temperature offset and drift (the old policy failed under a
   mains shift), sensor noise and bias, collector degradation (F_R tau alpha x0.85-1.0). Evaluation uses randomisation seeds never
   used in training.
3. **Pre-registration file** (signed and hashed before any training): reward weights (D3), acceptance rule (R12), seed list,
   budget, checkpoint-selection rule, O3 band, hygiene guardrail.

### L14 - algorithm benchmark and sharing (O3-6, O3-7; gate G7)

1. **Timing benchmark** first (plan 14.3): 50,000 transitions per algorithm at 150 s; peak RAM per process (the old PPO process
   used about 1.6 GB, so at most three ran in parallel on this laptop).
2. **Staged benchmark** (plan 14.2): SAC (discrete/categorical variant, flow is not an action), PPO, DQN (Double/Dueling, named),
   RecurrentPPO; identical observation, reward, budget and seeds; 5 seeds each. Stage 1 on regime 1 (largest population) and
   regime 3 (cold, worst hygiene); stage 2 extends only the algorithms that are not clearly worse to regimes 0 and 2. Every run is
   kept, including collapsed ones.
3. **Checkpoint selection** on 2020-2021 at 18.75 s only.
4. **Forecast value report** (plan 10.2) for the surviving algorithms: no forecast, smart persistence, AnEn, perfect (upper bound
   only). A gain is material only above 1 % annual delivery or 2 points of shield-hour reduction.
5. **Sharing** (D5): A (specialist per regime) and B (one Uttarakhand policy with regime context); the Uttarakhand data and
   environment are exported in the common schema so the cross-state C/D run can use them.
6. **Gate G7:** the benchmark table is complete for every algorithm, seed, regime and forecast variant, with seed intervals.

### M2 - MATLAB checkpoint 2 (after L14)

Replay the best candidate per regime on the same day set O2 used for M1 (2021, clearest and 10th-percentile day): three tanks side
by side (water-only twin + B0, installed tank + B0, installed tank + trained policy), action timeline, shield activity, evening
retention, hygiene hours. Built like O2's `matlab/m1_checkpoint.m`: the kernel produces the hourly record, MATLAB recomputes the
energy balance and the metrics from it. Gate: the MATLAB values agree with Python within a declared tolerance (O2's M1 reached
4.9e-14).

### L15 - statistics and selection (O3-8)

1. Paired block bootstrap over days (blocks of 7 days) on 2020-2021, controller minus B0, per regime.
2. A candidate is accepted only if: zero hard-limit hours; annual delivery at 45 C >= 95 % of B0 in **every** regime; hygiene and
   evening retention not worse than B0 by more than the O3 band. Among accepted candidates, the largest shield-hour cut whose
   interval clears the band wins (R12). If none clears it, **B0 stays the policy**; that is a valid result (plan 8.5).
3. Final refit with 2022-2023 added (allowed now O2 is frozen), with the selected algorithm, weights and seeds unchanged.
4. Signed selection record: policy hashes, scaler, forecaster K and w, reward, thresholds, fallback.

### L16 - locked test, stress, release (O3-9 to O3-11; gate G8)

1. **One-shot test** on 2006-2010 at 18.75 s under the new lock, every regime and year, three reset states; selected policy, B0, B1,
   B2, B3 and the near-oracle side by side; 45 C primary, 50 C secondary. Exposure statement in the record.
2. **Report-only** 2024-2025 after the lock, labelled project-exposed.
3. **Stress** (plan 8.6 / 10.4): forecast error 10-50 %, bias and outage; dead, stuck, biased, noisy and delayed pyranometer; mains
   drift; demand 100 / 150 / 200 L/day; collector degradation; restart after power loss; out-of-distribution context falls back to B0.
4. **Release:** policy bundle with contract hash, simulator version, scaler, forecaster archive hash and weights hash; this
   becomes the input for the O4 twin (L17) and for the regenerated portal and dashboard.
5. **Gate G8:** zero hard-limit hours in every test and stress case; per-year results written; the result (a policy, or B0) stated
   in `docs/FINDINGS_COMMON100L.md`.

### M3 - MATLAB checkpoint 3 (after L16)

Forecast with its band, final policy vs MPC vs near-oracle on the locked-test days, and the edge cases (clear, no sun, cloud,
cold, heat wave, sensor noise and blackout, dead pyranometer) with the fallback to B0. Gate: zero hard-limit hours, relative and
absolute energy closure reported.

---

## 4. After L16

- **Portal, dashboard and hub:** `app/`, `scripts/make_plots.py`, `hub/page_uttarakhand.py` and the deploy vendor tree point at the
  new results; the legacy 50 L dashboard is kept as an archived page.
- **O4 hand-off** (`scripts/m11_o4_handoff.py`): regenerated for the common plant and the released policy (or B0), all regimes.
- **Cross-state:** strategies C and D (plan 8.2, R13) run jointly with Rajasthan, Tamil Nadu and Assam once their environments
  pass G5 on the same schema.

## 5. Compute and order of work

| Block | Estimate (to be replaced by the L14 benchmark) |
|---|---|
| L10 code and tests | 3-5 days |
| L11 baselines, near-oracle, MPC, band | 1-2 weeks (kernel rollouts; one PCM regime-year is about 1.3 s through the stepper at 150 s, about 8x that at 18.75 s) |
| L12 forecaster (+ PS fetch) | 1-2 weeks, partly in parallel with L11 |
| L13 | 2-3 days |
| L14 stage 1 + 2 | 4 algorithms x 5 seeds x 4 regimes = 80 runs at 600k steps; at most 3 processes at a time on this laptop; stage 1 alone is 40 runs |
| L15-L16, M2, M3 | 1-2 weeks |

## 6. Risks and the likely outcome

- **Regimes 0-2 have something to control.** At 175 L/day the draw exceeds the tank and the PCM adds evening delivery; the
  PCM guard (62 C) fires for hundreds of hours a year under B0. A controller that times the charge can cut PCM-shield hours and
  may keep more heat for the evening. Whether that clears the O3 band is the L11 question.
- **Regime 1 is fragile.** Its PCM margin is the smallest (7 of 17 O2 sensitivities lose the verdict); a policy tuned to it may
  not transfer, and stress cases (mains, demand, degradation) matter most there.
- **Regime 3 is a hygiene problem.** B0 reaches 60 C on only 20 % of days; keeping the tank below the 72 C guard and reaching 60 C
  pull the same lever. The hygiene guardrail (D6) may decide the selection; B0 staying the policy there is a valid result.
- **Forecaster pressure input (D1).** Without the PS fetch the weather group is unavailable; the analogs then use Kc only.
- **Test exposure.** 2006-2010 was used by O2 twice and by the old O3 test; it is still the plan's confirmatory set, disclosed.
- **Open O2 items.** Collector area basis and F_R values are unsourced; the PCM picks sit at the 40 % bound; results are simulator
  results, never "validated" (R17).

## 7. Tracker

| Level | Status |
|---|---|
| D1-D9 signed | D1-D8 accepted 2026-11-23 (revision 1); D2, D4, D6 restated and D9 added for 175 L/day: to confirm |
| L10 contract, stepper, safety (G5) | **done 2026-11-24** (64 tests pass) |
| L11 baselines, near-oracle, MPC, H2, O3 band (G6) | **done 2026-11-25** |
| L12 forecaster (G9) | **done 2026-11-25** |
| L13 scenarios, randomisation, pre-registration | **done 2026-11-25**; exploratory addendum A1 registered 2026-11-29 (lam only) |
| L14 benchmark (G7) | **done 2026-11-29**: stages 1-2 (80 runs), sharing-B, forecast value, A1 |
| M2 | **PASS 2026-11-29** (12 / 12) |
| L15 selection | **done 2026-11-29**: no candidate clears the band, B0 stays the policy in all regimes |
| L16 locked test, stress, release (G8) | **done 2026-11-29**: run o3test_e14092fc3f75, 0 hard-limit hours in every test / report / stress run |
| M3 | **PASS 2026-11-29** (273 / 273 records) |
| Findings | `docs/FINDINGS_COMMON100L.md` |
