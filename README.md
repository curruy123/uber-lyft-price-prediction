# Which Factors Best Predict Uber and Lyft Prices?

Kyle & Gioanna, Applied Machine Learning (UPenn). This repository contains the baseline checkpoint (November 9, 2026) and the final analysis (November 30, 2026).

**Question:** How much held-out RMSE does each feature group (distance, ride type, time, route, weather) add to a linear price model, and does that ranking differ between Uber and Lyft?

## Layout
| Path | Contents |
|---|---|
| `notebooks/Uber_Lyft_Final_Submission.ipynb` | **Final submission notebook (v4)**, executed, with outputs. Reproduces the frozen analysis unchanged and adds audit and reporting checks: the two-file timestamp audit, paired comparisons against the course baseline, day-block intervals for the Lyft surge breakdown, the paper's four-panel figure, a complete daily surge table, and assertions that every reported paper value is reproduced |
| `outputs/final_submission/` | Tables and figures written by the final submission notebook |
| `src/final_analysis.py` | **Final analysis**: timestamp check, per-platform OLS with a ride type × distance interaction, mean-price predictors, ridge, feature-group ablation per platform with paired day-block bootstrap intervals and single-day differences, surge error breakdown, and the once-only test evaluation (Dec 16–18) |
| `notebooks/final_analysis.ipynb` | Same code as a notebook, executed, with real outputs and figures (also runs in Colab: upload `cab_rides.txt` and `weather.csv`, then Run all) |
| `src/build_final_notebook.py` | Rebuilds the executed final notebook from the script |
| `src/paper_figure.py` | Figure 1 of the paper (ablation, validation and test) |
| `outputs/final/` | Final tables, figures and run log |
| `src/baseline_checkpoint.py` | Full pipeline: cleaning, weather as-of merge, chronological split, OLS, time-ordered Ridge tuning, paired day-block bootstrap, Lyft/Uber surge audit |
| `notebooks/baseline_checkpoint.ipynb` | Same code, executed, with real outputs |
| `src/build_notebook.py` | Rebuilds the executed notebook from the script |
| `src/diag_*.py` | Checks comparing the two ride files' timestamps |
| `src/verify_ols_numpy.py` | Independent numpy recomputation of the OLS validation metrics |
| `outputs/` | Tables (date coverage, partitions, CV, results, surge by date) and the run log |
| `reports/` | `baseline.txt` (checkpoint submission) and `METHODS_NOTES.md` (rationale for each choice) |

## Reproduce
```bash
pip install -r requirements.txt
# put data files in data/ (see data/README.md)
# final submission notebook: in Colab upload cab_rides.txt and weather.csv (optionally cab_rides.csv
# for the two-file timestamp audit), then Run all; it writes outputs/ (committed copy: outputs/final_submission/)
# final analysis script (about 3 minutes; writes outputs/final/ and the executed notebook)
DATA_DIR=data OUT_DIR=outputs/final python src/build_final_notebook.py
python src/paper_figure.py
# baseline checkpoint
python src/baseline_checkpoint.py --rides data/cab_rides_1.txt --weather data/weather.csv --out outputs
DATA_DIR=data python src/verify_ols_numpy.py
```
The split uses fixed calendar dates (Boston time). `random_state=42` applies to the bootstrap and to the random-split diagnostic.

## Final results (test period Dec 16–18, 2018, scored once on Nov 30, 2026)
The final submission notebook reproduces every number below exactly (its paper-value checks all pass) and adds day-block intervals for the Lyft surge breakdown: test RMSE $9.806 [6.977, 10.987] for surge-priced quotes vs. $1.740 [1.607, 1.953] for the rest, with surge quotes producing 70.7% [37.7%, 83.9%] of Lyft's squared error. Pooled vs. per-platform interaction OLS on test: −0.002 [−0.026, +0.016], unresolved.

Models refit on Nov 25–Dec 15. RMSE in dollars with paired 95% day-block bootstrap intervals. **The test period has only three days:** resampling three days cannot reliably capture broader day-to-day variation, even with 107,712 test quotes, so treat every test interval as a rough guide.

| Model | Test RMSE | Δ vs. pooled OLS baseline |
|---|---|---|
| Mean price (pooled) | 9.229 [8.913, 9.578] | +6.237 [+5.979, +6.751] |
| Pooled OLS (course baseline) | 2.991 [2.305, 3.576] | — |
| Per-platform OLS + ride type × distance (final) | 2.616 [1.752, 3.288] | −0.376 [−0.554, −0.288] |
| Per-platform ridge + ride type × distance (α=1000) | 2.601 [1.775, 3.273] | −0.390 [−0.531, −0.303] |

Increase in test RMSE when each group is removed from the final model:

| Group | Uber | Lyft |
|---|---|---|
| Ride type | +5.975 [5.506, 6.483] | +6.165 [5.770, 6.941] |
| Distance | +1.230 [1.103, 1.510] | +1.159 [0.964, 1.503] |
| Route | +0.029 [−0.002, 0.042] | +0.029 [0.021, 0.039] |
| Time | −0.053 [−0.345, 0.063] | −0.045 [−0.283, 0.142] |
| Weather | −0.052 [−0.238, 0.022] | −0.082 [−0.321, 0.045] |

Every Lyft − Uber difference in these increases has an interval that includes zero, so the platform differences are **unresolved** (not shown to be equal). Ridge minus OLS for the final specification is −0.015 [−0.059, +0.023], also unresolved. Recorded surge multipliers above one appear only for Lyft, so surge cannot be compared across platforms; surge-priced quotes produce 70.7% of Lyft's test squared error. The `status` / `Δ status` columns in `outputs/final/` label each comparison. Full tables: `outputs/final/`.

## Checkpoint results (validation period Dec 12–15, 2018; test period Dec 16–18 untouched)
| Model | RMSE | MAE | R² | 95% day-block CI |
|---|---|---|---|---|
| Linear regression | 3.899 | 2.315 | 0.846 | [3.495, 4.253] |
| Ridge (α=1000) | 3.924 | 2.310 | 0.844 | [3.512, 4.279] |

## Known data issue
`cab_rides.csv` and `cab_rides_1.txt` match on every column except `time_stamp`. The `.csv` timestamps appear shuffled: only 4.3% of timestamps map to a single route, against 98.2% in the `.txt`, and Lyft surge autocorrelation is 0.02 against 0.70 in the `.txt`. The analysis uses the `.txt` copy. Its provenance still needs to be confirmed against a fresh Kaggle download.

The early paper draft (November 2026) read `cab_rides.csv` by mistake, so its date-based split was random in effect (validation RMSE 2.975, close to the random-split 2.91). Those numbers are superseded. `src/final_analysis.py` re-checks the timestamps on load and stops if the shuffled file is used.
