# Method and limits

Results: `../final_output/OBJ3_FINAL_OUTPUT.md`.

## Method
- Environment: Objective 2's compiled kernel called one hour at a time (`o3c/plant.py`); matches its annual run to
  ~1e-11 kWh. Control step 1 h; physics substep 150 s (training, search), 37.5 s (confirmation, final).
- Weather: train 2016-19, validate 2020-21, final 2022-23. 2006-15 and 2024-25 are refused by the code.
- Reward: `(E_del45 - 0.10 x guard_hours) / e0 - 100 x over_limit_hours`, e0 = water-only twin's mean hourly
  delivery on 2016-19 (`results_o3c/reward_normalisers.json`). The 0.10 exchange rate was chosen on a 2020-21
  headroom run.
- Observation (17): see `o3c/env.py` and `../final_output/reports/O4_HANDOFF.md`.
- Benchmark: DQN, PPO, SAC x 3 regimes x 5 seeds x 300k steps, same environment, reward and checkpoint rule.
- B1: flow 0.050 kg/s, dropping to 0.010 when the top node reaches 68 / 68 / 65 C. Re-tuning over all three anchors
  (`o3c/b1a.py`) selected the same settings.
- Safety: bypass at 72 C water / 62 C PCM, hard limits 75 / 65 C, inside the physics kernel.
- Pre-registration: `results_o3c/preregistration.json` hashes five code files (`plant.py`, `env.py`, `reward.py`,
  `controllers.py`, `evaluate.py`) and the nine selected models. **Do not edit or rename any of them.**
- Contract: Objective 2's `c24` check, 33/33 passed. Baseline paired gains on 2020-21 are 129.5 / 117.2 /
  120.1 kWh/yr, equal to the contract's values for those years and within the core band of the sealed
  137.3 / 122.4 / 134.0 (which were measured on 2006-10; those years were not loaded).

## Limits
- Collector F_R does not depend on flow, so part of the flow behaviour is a model artefact.
- F_R*tau-alpha and F_R*U_L were not re-fitted for 2.0 m2.
- 2020-21 chose the Objective 2 design, the reward rate, B1 and the policies. 2022-23 had already been seen by
  Objective 2 at constant flow.
- Policies observe the irradiance of the hour being controlled (a 1-hour-old reading showed no loss).
- The AI policies were not retrained for the water-only tank, so the guard-hour reduction is not shown to be
  specific to PCM (the B1 rule on the plain tank loses delivery and adds guard hours).
- Not built: recurrent PPO, MPC, forecast-aware rule. The contract's charge/discharge/bypass actions are not used.
- No field validation.

## The old 2.5 m2 / 300 L work
Removed from this folder on 2026-12-05. Its results must not be compared with or mixed into the numbers above.
It can still be read in git history: commit `bd46d18` of the author's local working repository, and commit `86885c4` (before the
rebuild) of the team repository.
