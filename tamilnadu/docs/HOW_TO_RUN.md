# How to run

Run every command from the folder that holds `o3c/` (`objective3/` locally, `tamilnadu/` in the team repository).

Objective 2's code and sealed contracts are needed: the sibling folder `../objective2_design_optimization` locally,
or `deploy/vendor/objective2-tamilnadu/` in the team repository.

Set these first (PowerShell):

```powershell
$env:OMP_NUM_THREADS=1; $env:NUMBA_NUM_THREADS=1; $env:MKL_NUM_THREADS=1
```

## Safe to run (checks, replay, reports)

```powershell
python -m pytest tests_o3c -q
```

```powershell
streamlit run o3c/portal.py
```

```powershell
python -m o3c.forecast_check
```

```powershell
python -m o3c.final_output
```

`python -m o3c.acceptance` re-runs the 2020-21 baseline and rewrites `results_o3c/acceptance_*.csv` with the same
values. `python -m o3c.plain_tank`, `python -m o3c.plots` and `python -m o3c.export_numpy` rebuild their own files.

## Do NOT re-run in this folder
These produced the frozen results. Running them again overwrites models or selection files that the
pre-registration depends on. Copy the folder elsewhere first if you want to reproduce them.

```
python -m o3c.headroom --oracle
python -m o3c.normalisers
python -m o3c.b1
python -m o3c.train --grid --workers 5     # about 5 h on a 10-core laptop
python -m o3c.evaluate select
python -m o3c.evaluate faults
```

`python -m o3c.evaluate prereg` and `final` have been run and refuse to run again.

The team repository holds only the three selected SAC models, not all 45 training runs.
