# Which Factors Best Predict Uber and Lyft Prices?

Kyle & Gioanna, Applied Machine Learning (UPenn). This repository contains the baseline checkpoint from November 9, 2026.

**Question:** How much held-out RMSE does each feature group (distance, ride type, time, route, weather) add to a linear price model, and does that ranking differ between Uber and Lyft?

## Layout
| Path | Contents |
|---|---|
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
python src/baseline_checkpoint.py --rides data/cab_rides_1.txt --weather data/weather.csv --out outputs
DATA_DIR=data python src/verify_ols_numpy.py
```
The split uses fixed calendar dates (Boston time). `random_state=42` applies to the bootstrap and to the random-split diagnostic.

## Key results (validation period Dec 12–15, 2018; test period Dec 16–18 untouched)
| Model | RMSE | MAE | R² | 95% day-block CI |
|---|---|---|---|---|
| Linear regression | 3.899 | 2.315 | 0.846 | [3.495, 4.253] |
| Ridge (α=1000) | 3.924 | 2.310 | 0.844 | [3.512, 4.279] |

## Known data issue
`cab_rides.csv` and `cab_rides_1.txt` match on every column except `time_stamp`. The `.csv` timestamps appear shuffled: only 4.3% of timestamps map to a single route, against 98.2% in the `.txt`, and Lyft surge autocorrelation is 0.02 against 0.70 in the `.txt`. The analysis uses the `.txt` copy. Its provenance still needs to be confirmed against a fresh Kaggle download.
