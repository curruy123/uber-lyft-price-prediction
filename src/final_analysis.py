# -*- coding: utf-8 -*-
"""Stats for DS: Rideshare Project (v2)

# Which Factors Best Predict Uber and Lyft Prices?
Kyle and Gioanna | Stats for Data Science

## **Part 1: Introduction**

**Research question.** How much does held-out RMSE change when we remove distance, ride type, time,
route, or weather from a linear price model, and does that ranking differ between Uber and Lyft?

**What changed since the early draft.**
- The draft loaded `cab_rides.csv`, whose `time_stamp` column is shuffled relative to the other
  columns (Section 2.2 checks this). Every chronological result in the draft was therefore a random
  split in effect. This version loads `cab_rides.txt`, which reproduces the baseline checkpoint.
- Main models are now fit **separately for each platform**, so removing ride type no longer also
  removes the platform.
- Added a **ride type x distance** interaction (each product gets its own price per mile), chosen or
  rejected by time-ordered CV inside the development period.
- Added **mean-price predictors** for scale, the **single-day differences** next to every bootstrap
  interval, a practical-size flag, and the key figure.
- The final test evaluation is written but switched off (`SCORE_TEST = False`).

**Run in Colab.** Upload `cab_rides.txt` and `weather.csv` in the Files sidebar, then Runtime -> Run all.
For local Jupyter, put both files beside the notebook or set `DATA_DIR`.

**Data:** [Uber & Lyft Cab Prices](https://www.kaggle.com/datasets/ravi72munde/uber-lyft-cab-prices) (CC0).

## **Part 2: Data Loading & Processing**

### 2.1 Setup and loading
"""

import io, os, warnings
import sklearn
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TZ = "America/New_York"          # Boston local time defines "calendar date" and hour
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000]
N_BOOT = 2000
WEATHER_TOLERANCE = pd.Timedelta("2h")   # max age of the weather reading attached to a quote

# Chronological partition (calendar dates, Boston time); no date appears in more than one partition.
VAL_DATES = ["2018-12-12", "2018-12-13", "2018-12-14", "2018-12-15"]
TEST_DATES = ["2018-12-16", "2018-12-17", "2018-12-18"]

# Analysis frozen on 2026-11-30: per-platform OLS + ride type x distance as the full model,
# Dec 12 kept as its own bootstrap day. The test dates were then scored once (SCORE_TEST = True).
# Do not change any modelling choice above Part 7; rerunning reproduces the same test numbers.
SCORE_TEST = True

# Early CV folds can meet day-of-week levels absent from their training dates;
# OneHotEncoder(handle_unknown="ignore") maps them to the reference level. Expected, so silenced.
warnings.filterwarnings("ignore", message="Found unknown categories")
pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 200)

OUT = os.environ.get("OUT_DIR", "outputs")      # where tables and figures are written
os.makedirs(OUT, exist_ok=True)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def metrics(y, p):
    return {"RMSE": rmse(y, p), "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}


def verdict(lo, hi):
    """Describe a paired difference by its 95% interval: resolved only if the interval excludes zero.
    An interval that includes zero leaves the difference unresolved; it does not show a tie."""
    return "interval excludes zero" if (lo > 0 or hi < 0) else "unresolved (interval includes zero)"


def section(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


def show(df):
    try:
        display(df)          # Jupyter / Colab
    except NameError:
        print(df.to_string())


def read_table(path):
    """Read a CSV-formatted file. The .txt ride file is UTF-16: decode it in Python first, because some
    pandas versions mis-parse UTF-16 directly. Other files are UTF-8, with or without a byte-order mark."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return pd.read_csv(io.StringIO(raw.decode("utf-16")))
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")


# Colab: files uploaded to /content. Elsewhere: the current folder, or DATA_DIR if set (e.g. DATA_DIR=data).
DATA_DIR = Path(os.environ.get("DATA_DIR", "/content" if Path("/content").is_dir() else "."))
# The UTF-16 ride file is called cab_rides.txt here; the repo's data/README calls the same file cab_rides_1.txt.
RIDES_FILE = next((n for n in ("cab_rides.txt", "cab_rides_1.txt") if (DATA_DIR / n).is_file()), "cab_rides.txt")
WEATHER_FILE = "weather.csv"
missing = [n for n in (RIDES_FILE, WEATHER_FILE) if not (DATA_DIR / n).is_file()]
if missing:
    raise FileNotFoundError(f"Missing {', '.join(missing)} in {DATA_DIR}. Upload cab_rides.txt and weather.csv, or set DATA_DIR.")

rides_raw = read_table(DATA_DIR / RIDES_FILE)
weather_raw = read_table(DATA_DIR / WEATHER_FILE)
print("pandas", pd.__version__, "| scikit-learn", sklearn.__version__)
print("rides:", rides_raw.shape, "(expected (693071, 10)) | weather:", weather_raw.shape, "(expected (6276, 8))")
print("\nMissing values (rides):\n", rides_raw.isna().sum().to_string())
print("\nMissing price by platform/product:\n",
      rides_raw[rides_raw.price.isna()].groupby(["cab_type", "name"]).size().to_string())

"""### 2.2 Check that the timestamps are real

One request to the ride APIs returns every product for one route at one moment, so quotes that share
an exact millisecond timestamp should come from a single route. Recorded Lyft surge should also come
in bursts, varying from day to day far more than chance would allow. In a file whose timestamps were
shuffled, neither holds. The surge part uses non-test dates only.
"""

section("A0. TIMESTAMP CHECK")
sizes = rides_raw.groupby("time_stamp").size()
shared = rides_raw[rides_raw.time_stamp.map(sizes) > 1]
per_ts = shared.groupby("time_stamp").agg(src=("source", "nunique"), dst=("destination", "nunique"),
                                          cab=("cab_type", "nunique"))
one_route = float(((per_ts.src == 1) & (per_ts.dst == 1)).mean())
one_platform = float((per_ts.cab == 1).mean())
print(f"timestamps shared by >1 quote: {len(per_ts):,}")
print(f"  share whose quotes all have the same route:    {one_route:.3f}")
print(f"  share whose quotes all have the same platform: {one_platform:.3f}")

lyft_raw = rides_raw[rides_raw.cab_type == "Lyft"]
lyft_date = (pd.to_datetime(lyft_raw.time_stamp, unit="ms", utc=True)
             .dt.tz_convert(TZ).dt.strftime("%Y-%m-%d"))
non_test = ~lyft_date.isin(TEST_DATES)
surge_day = (lyft_raw.surge_multiplier[non_test] > 1).groupby(lyft_date[non_test]).agg(["mean", "size"])
p_all = (lyft_raw.surge_multiplier[non_test] > 1).mean()
chance_sd = np.sqrt(p_all * (1 - p_all) / surge_day["size"]).mean()
print("\nLyft surge rate by date (non-test dates, %):\n", (surge_day["mean"] * 100).round(1).to_string())
print(f"SD of daily surge rate: {surge_day['mean'].std() * 100:.2f} points "
      f"(about {chance_sd * 100:.2f} expected if surge were spread evenly over days)")
assert one_route > 0.9, ("Quotes sharing a timestamp come from different routes: the time_stamp column "
                         "looks shuffled. Use cab_rides.txt, not cab_rides.csv.")

"""### 2.3 Clean the fare quotes

Remove quotes without a price and exact duplicates. The target is the quoted fare, in dollars.
"""

section("A. CLEANING")
n0 = len(rides_raw)
r = rides_raw.copy()
m = r.price.isna()
print(f"  dropped {int(m.sum()):>7,}  price missing (Uber 'Taxi' product returns no fare)")
r = r[~m]
m = r.drop(columns="id").duplicated(keep="first")
print(f"  dropped {int(m.sum()):>7,}  exact duplicate quote (all fields equal except id)")
r = r[~m]
print(f"rows before cleaning: {n0:,}   after: {len(r):,}   (expected 637,971)")
bad = r[["distance", "name", "source", "destination", "cab_type"]].isna().sum()
assert bad.sum() == 0 and r.name.map(type).eq(str).all(), (
    f"Some quotes have a missing or non-text product name, distance or route: {bad.to_dict()}. "
    "The ride file did not load as expected; re-upload cab_rides.txt.")
rp = r.groupby(["source", "destination", "name"]).size()
print(f"route x product combos: {len(rp)}; quotes per combo: median {rp.median():.0f}, "
      f"min {rp.min()}, max {rp.max()}")

"""### 2.4 Build the time features

Convert timestamps to Boston local time before deriving the date, hour, and weekday.
The coverage table shows that several dates are partial (for example, Dec 12 covers 22:25-23:55 only).
"""

section("A. TIME FEATURES AND DATE COVERAGE")
r["ts"] = pd.to_datetime(r.time_stamp, unit="ms", utc=True).astype("datetime64[ns, UTC]")
r["ts_local"] = r.ts.dt.tz_convert(TZ)
r["date"] = r.ts_local.dt.strftime("%Y-%m-%d")
r["hour"] = r.ts_local.dt.hour.astype(str)
r["dow"] = r.ts_local.dt.day_name()
dates = sorted(r.date.unique())
print("distinct calendar dates (Boston time):", len(dates))
cov = (r.groupby("date")
         .agg(weekday=("dow", "first"), rows=("price", "size"),
              uber=("cab_type", lambda s: (s == "Uber").sum()),
              lyft=("cab_type", lambda s: (s == "Lyft").sum()),
              first_quote=("ts_local", lambda s: s.min().strftime("%H:%M")),
              last_quote=("ts_local", lambda s: s.max().strftime("%H:%M"))))
print(cov.to_string())
cov.to_csv(f"{OUT}/date_coverage.csv")

"""### 2.5 Match quotes with weather

Use the most recent reading for the pickup neighborhood, within two hours before the quote.
"""

section("A. WEATHER MERGE (backward as-of by pickup neighbourhood)")
w = weather_raw.copy()
w["w_ts"] = pd.to_datetime(w.time_stamp, unit="s", utc=True).astype("datetime64[ns, UTC]")
wcols = ["temp", "clouds", "pressure", "rain", "humidity", "wind"]
w = w.rename(columns={"location": "source"})[["source", "w_ts"] + wcols].sort_values("w_ts")
r = pd.merge_asof(r.sort_values("ts"), w, left_on="ts", right_on="w_ts", by="source",
                  direction="backward", tolerance=WEATHER_TOLERANCE)
lag = (r.ts - r.w_ts).dt.total_seconds() / 60
print(f"rows with a weather reading within {WEATHER_TOLERANCE}: {r.w_ts.notna().sum():,}; "
      f"unmatched: {r.w_ts.isna().sum():,} (kept; imputed in-fold)")
assert (lag.dropna() >= 0).all(), "future weather leaked"

"""### 2.6 Select the predictors

Five groups: distance, ride type, time, route, and weather. The surge multiplier, ids and
`cab_type` are not predictors (`cab_type` is used only to split the data by platform). Optionally,
a ride type x distance interaction gives each product its own price per mile. It belongs to both
the distance and the ride type groups, so removing either group also removes the interaction.
"""

NUM = ["distance", "temp", "clouds", "pressure", "humidity", "wind"]
RAIN = ["rain"]
CAT = ["name", "source", "destination", "hour", "dow"]
GROUPS = {"distance": ["distance"], "ride type": ["name"], "time": ["hour", "dow"],
          "route": ["source", "destination"],
          "weather": ["temp", "clouds", "pressure", "rain", "humidity", "wind"]}
ALL_GROUPS = tuple(GROUPS)
X_COLS = NUM + RAIN + CAT
print("predictor groups:", GROUPS)

"""## **Part 3: Chronological Split**

Development: Nov 25 - Dec 9. Validation: Dec 12-15. Final test: Dec 16-18 (not scored unless
`SCORE_TEST = True`). Inside development, three expanding-window folds each validate on two dates.
"""

section("B. CHRONOLOGICAL SPLIT")
dev_dates = [d for d in dates if d < VAL_DATES[0]]
assert set(dev_dates).isdisjoint(VAL_DATES) and set(VAL_DATES).isdisjoint(TEST_DATES)
assert set(dev_dates) | set(VAL_DATES) | set(TEST_DATES) == set(dates)
r["part"] = np.select([r.date.isin(dev_dates), r.date.isin(VAL_DATES)], ["dev", "val"], "test")
part = (r.groupby("part", sort=False)
          .agg(first_date=("date", "min"), last_date=("date", "max"), n_dates=("date", "nunique"),
               rows=("date", "size"), uber=("cab_type", lambda s: (s == "Uber").sum()),
               lyft=("cab_type", lambda s: (s == "Lyft").sum()))
          .reindex(["dev", "val", "test"]))
part["pct"] = (part.rows / part.rows.sum() * 100).round(2)
print(part.to_string())
part.to_csv(f"{OUT}/partitions.csv")

dev = r[r.part == "dev"].copy()
val = r[r.part == "val"].copy()
test = r[r.part == "test"].copy() if SCORE_TEST else None   # test rows stay unused until Part 8
del r

tail = dev_dates[-6:]
FOLDS = []
for i in range(3):
    vb = tail[2 * i: 2 * i + 2]
    FOLDS.append(([d for d in dev_dates if d < vb[0]], vb))
for k, (tr, vb) in enumerate(FOLDS, 1):
    print(f"  fold {k}: train {tr[0]}..{tr[-1]} ({dev.date.isin(tr).sum():,} rows)"
          f" -> validate {vb} ({dev.date.isin(vb).sum():,} rows)")

"""## **Part 4: Models**

### 4.1 Pipelines

All imputation, scaling and encoding is fitted on the training rows of each fit. `PerPlatform`
fits one copy of a pipeline on Uber quotes and another on Lyft quotes; each quote is predicted by
its own platform's model. The mean predictors return the development mean price (pooled or per
platform) and set the scale for the RMSEs.
"""


class RideTypeByDistance(BaseEstimator, TransformerMixin):
    """distance x one-hot(ride type), dropping the first ride type, whose slope is the main distance term."""

    @staticmethod
    def _split(X):
        if hasattr(X, "columns"):                      # DataFrame: select by name
            return X["name"].astype(str).to_numpy(), X["distance"].astype(float).to_numpy()
        A = np.asarray(X, dtype=object)                # array: the text column is the ride type
        i = 0 if isinstance(A[0, 0], str) else 1
        return A[:, i].astype(str), A[:, 1 - i].astype(float)

    def fit(self, X, y=None):
        names, _ = self._split(X)
        self.levels_ = sorted(set(names))[1:]
        return self

    def transform(self, X):
        names, dist = self._split(X)
        return np.column_stack([(names == lv) * dist for lv in self.levels_])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"distance_x_{lv}" for lv in self.levels_], dtype=object)


def make_pipe(model, groups=ALL_GROUPS, interaction=False):
    keep = {c for g in groups for c in GROUPS[g]}
    blocks = [
        ("num", lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("rain", lambda: Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)),
                                   ("sc", StandardScaler())]), RAIN),
        ("cat", lambda: OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT),
    ]
    parts = [(name, build(), [c for c in cols if c in keep])
             for name, build, cols in blocks if any(c in keep for c in cols)]
    if interaction and {"distance", "ride type"} <= set(groups):
        parts.append(("rxd", Pipeline([("x", RideTypeByDistance()), ("sc", StandardScaler())]),
                      ["name", "distance"]))
    return Pipeline([("pre", ColumnTransformer(parts)), ("model", model)])


class Pooled:
    """One pipeline for all quotes."""

    def __init__(self, build):
        self.build = build

    def fit(self, df, y):
        self.model_ = self.build().fit(df[X_COLS], y)
        return self

    def predict(self, df):
        return self.model_.predict(df[X_COLS])


class PerPlatform:
    """One pipeline per platform; each quote is predicted by its own platform's model."""

    def __init__(self, build):
        self.build = build

    def fit(self, df, y):
        self.models_ = {cab: self.build().fit(g[X_COLS], y.loc[g.index]) for cab, g in df.groupby("cab_type")}
        return self

    def predict(self, df):
        out = pd.Series(np.nan, index=df.index)
        for cab, g in df.groupby("cab_type"):
            out.loc[g.index] = self.models_[cab].predict(g[X_COLS])
        return out.to_numpy()


def ols(groups=ALL_GROUPS, interaction=False, per_platform=True):
    wrap = PerPlatform if per_platform else Pooled
    return wrap(lambda: make_pipe(LinearRegression(), groups, interaction))


def ridge(alpha, interaction=False, per_platform=True):
    wrap = PerPlatform if per_platform else Pooled
    return wrap(lambda: make_pipe(Ridge(alpha=alpha), ALL_GROUPS, interaction))


"""### 4.2 Time-ordered cross-validation inside the development period

Compare four OLS specifications (pooled or per platform, with or without the ride type x distance
interaction) and tune Ridge. Selection uses the lowest mean fold RMSE, as at the checkpoint. The
validation dates play no part in these choices.
"""

section("C. TIME-ORDERED CV (development dates only)")


def cv_rmse(build):
    out = []
    for k, (tr, vb) in enumerate(FOLDS, 1):
        a, b = dev[dev.date.isin(tr)], dev[dev.date.isin(vb)]
        p = build().fit(a, a.price).predict(b)
        out.append({"fold": k, "rmse": rmse(b.price, p), "n": len(b), "sse": float(((b.price - p) ** 2).sum())})
    f = pd.DataFrame(out)
    return {**{f"fold{k}": x for k, x in zip(f.fold, f.rmse)}, "mean_fold_rmse": f.rmse.mean(),
            "pooled_rmse": float(np.sqrt(f.sse.sum() / f.n.sum()))}


OLS_SPECS = {
    "Pooled OLS": dict(per_platform=False, interaction=False),
    "Pooled OLS + type x distance": dict(per_platform=False, interaction=True),
    "Per-platform OLS": dict(per_platform=True, interaction=False),
    "Per-platform OLS + type x distance": dict(per_platform=True, interaction=True),
}
cv_rows = [{"model": name, "alpha": np.nan, **cv_rmse(lambda s=s: ols(**s))} for name, s in OLS_SPECS.items()]
cv_tab = pd.DataFrame(cv_rows)
cv_mean = cv_tab.set_index("model").mean_fold_rmse
FINAL_INTERACTION = bool(cv_mean["Per-platform OLS + type x distance"] < cv_mean["Per-platform OLS"])
FINAL_NAME = "Per-platform OLS" + (" + type x distance" if FINAL_INTERACTION else "")
print(f"final specification (per platform; interaction chosen by CV): {FINAL_NAME}")

ridge_rows = []
for label, s in [("Pooled Ridge", dict(per_platform=False, interaction=False)),
                 ("Per-platform Ridge" + (" + type x distance" if FINAL_INTERACTION else ""),
                  dict(per_platform=True, interaction=FINAL_INTERACTION))]:
    for al in ALPHAS:
        ridge_rows.append({"model": label, "alpha": al, **cv_rmse(lambda al=al, s=s: ridge(al, **s))})
ridge_tab = pd.DataFrame(ridge_rows)
best_alpha = {m: float(g.loc[g.mean_fold_rmse.idxmin(), "alpha"]) for m, g in ridge_tab.groupby("model")}
cv_all = pd.concat([cv_tab, ridge_tab], ignore_index=True)
show(cv_all.round(4))
cv_all.to_csv(f"{OUT}/cv_time_ordered.csv", index=False)
print("selected Ridge alpha (lowest mean fold RMSE):", best_alpha)

"""### 4.3 Validation results (Table 2)

Refit every model on all development dates and score December 12-15. Intervals resample whole
validation days (paired: every model sees the same resampled days). The `Δ vs pooled OLS` column is
the paired RMSE difference from the checkpoint baseline, listed with the four single-day differences.
`Δ status` says whether its interval excludes zero; a difference whose interval includes zero is
unresolved, not a tie.
"""

section("C. VALIDATION (fit on development, score Dec 12-15)")


def model_table(train, evalset, eval_dates, draws):
    """Fit every Table 2 model on `train`, score `evalset`; return (table, evalset with predictions)."""
    ridge_pooled = "Pooled Ridge"
    ridge_pp = [m for m in best_alpha if m.startswith("Per-platform")][0]
    models = {
        "Mean price (pooled)": Pooled(DummyRegressor),
        "Mean price (per platform)": PerPlatform(DummyRegressor),
        "Pooled OLS (checkpoint baseline)": ols(per_platform=False),
        f"Pooled Ridge (alpha={best_alpha[ridge_pooled]:g})": ridge(best_alpha[ridge_pooled], per_platform=False),
        "Pooled OLS + type x distance": ols(interaction=True, per_platform=False),
        "Per-platform OLS": ols(interaction=False),
        "Per-platform OLS + type x distance": ols(interaction=True),
        f"{ridge_pp} (alpha={best_alpha[ridge_pp]:g})": ridge(best_alpha[ridge_pp], FINAL_INTERACTION),
    }
    ev = evalset.copy()
    for i, (name, m) in enumerate(models.items()):
        ev[f"p{i}"] = m.fit(train, train.price).predict(ev)
    cols = [f"p{i}" for i in range(len(models))]
    base = cols[list(models).index("Pooled OLS (checkpoint baseline)")]
    rows = []
    for i, (name, c) in enumerate(zip(models, cols)):
        row = {"model": name, **metrics(ev.price, ev[c])}
        for scope, g in [("all", ev), ("Uber", ev[ev.cab_type == "Uber"]), ("Lyft", ev[ev.cab_type == "Lyft"])]:
            t = day_sse(g, [c, base], eval_dates)
            b = boot_rmse(t, c, draws)
            row[f"RMSE {scope}"] = rmse(g.price, g[c])
            row[f"CI {scope}"] = f"[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
            if scope == "all" and c != base:
                d = b - boot_rmse(t, base, draws)
                lo, hi = np.percentile(d, [2.5, 97.5])
                daily = np.sqrt(t[f"sse_{c}"] / t.n) - np.sqrt(t[f"sse_{base}"] / t.n)
                row["Δ vs pooled OLS"] = f"{rmse(g.price, g[c]) - rmse(g.price, g[base]):+.3f} [{lo:+.3f}, {hi:+.3f}]"
                row["single-day Δ"] = ", ".join(f"{x:+.3f}" for x in daily)
                row["Δ status"] = verdict(lo, hi)
        rows.append(row)
    # Does Ridge beat OLS for the final specification? Paired difference, same resampled days.
    names = list(models)
    c_ols, c_ridge = cols[names.index(FINAL_NAME)], cols[[n.startswith("Per-platform Ridge") for n in names].index(True)]
    t = day_sse(ev, [c_ols, c_ridge], eval_dates)
    d = boot_rmse(t, c_ridge, draws) - boot_rmse(t, c_ols, draws)
    daily = np.sqrt(t[f"sse_{c_ridge}"] / t.n) - np.sqrt(t[f"sse_{c_ols}"] / t.n)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"Ridge minus OLS ({FINAL_NAME}): {rmse(ev.price, ev[c_ridge]) - rmse(ev.price, ev[c_ols]):+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}]; single days: " + ", ".join(f"{x:+.3f}" for x in daily)
          + f" -> {verdict(lo, hi)}")
    return pd.DataFrame(rows), ev


def day_sse(df, cols, eval_dates):
    """Per-date row count and squared-error sums for each prediction column."""
    t = (df.assign(**{f"se_{c}": (df.price - df[c]) ** 2 for c in cols})
           .groupby("date").agg(n=("price", "size"), **{f"sse_{c}": (f"se_{c}", "sum") for c in cols})
           .reindex(eval_dates, fill_value=0))
    assert (t.n > 0).all(), "a date has no rows for this subset"
    return t


def boot_rmse(t, col, draws):
    """RMSE in each day-block bootstrap resample (rows of `draws` index the dates in `t`)."""
    return np.sqrt(t[f"sse_{col}"].to_numpy()[draws].sum(1) / t.n.to_numpy()[draws].sum(1))


VAL_DRAWS = np.random.default_rng(SEED).integers(0, len(VAL_DATES), size=(N_BOOT, len(VAL_DATES)))
print(f"{N_BOOT} resamples of {len(VAL_DATES)} validation dates; distinct day-multisets drawn: "
      f"{len({tuple(sorted(x)) for x in VAL_DRAWS})}")
print("validation rows per date:", val.groupby("date").size().to_dict())
table2, val_pred = model_table(dev, val, VAL_DATES, VAL_DRAWS)
show(table2.round(3))
table2.to_csv(f"{OUT}/table2_validation_models.csv", index=False)

"""## **Part 5: Diagnostics**

### 5.1 Random split diagnostic

A random split puts near-identical repeated quotes on both sides, so it flatters the same pipeline.
Development and validation rows only.
"""

section("D. DIAGNOSTIC: random 80/20 split on development+validation rows (test excluded)")
from sklearn.model_selection import train_test_split
dv = pd.concat([dev, val]).reset_index(drop=True)
tr_i, te_i = train_test_split(np.arange(len(dv)), test_size=0.2, random_state=SEED)
p = make_pipe(LinearRegression()).fit(dv.iloc[tr_i][X_COLS], dv.iloc[tr_i].price).predict(dv.iloc[te_i][X_COLS])
print("random-split pooled OLS:", {k: round(v, 4) for k, v in metrics(dv.iloc[te_i].price, p).items()})

"""### 5.2 Recorded surge by platform and date, and how much of Lyft's error it explains

Surge is excluded from the fare model (the quoted fare is computed from it), so surge-priced quotes
are hard to predict. Development and validation dates only.
"""

section("E. SURGE AUDIT (dev + validation dates)")
s = pd.concat([dev, val])
s["surge_flag"] = s.surge_multiplier > 1
byp = s.groupby("cab_type").surge_flag.agg(surge_n="sum", n="size")
byp["pct"] = (byp.surge_n / byp.n * 100).round(3)
print(byp.to_string())
byd = s.pivot_table(index="date", columns="cab_type", values="surge_flag", aggfunc=["sum", "size"])
byd.columns = [f"{c}_{'surge' if a == 'sum' else 'n'}" for a, c in byd.columns]
byd["Lyft_pct"] = (byd.Lyft_surge / byd.Lyft_n * 100).round(2)
byd["part"] = np.where(byd.index.isin(VAL_DATES), "val", "dev")
print("\n", byd.to_string())
byd.to_csv(f"{OUT}/surge_by_date.csv")

def lyft_error_by_surge(table, ev):
    """Lyft RMSE and share of squared error for surge-priced vs other quotes, final model."""
    col = f"p{list(table.model).index(FINAL_NAME)}"
    lv = ev[ev.cab_type == "Lyft"].assign(surge=lambda d: d.surge_multiplier > 1)
    lv["se"] = (lv.price - lv[col]) ** 2
    out = lv.groupby("surge").agg(n=("price", "size"), rmse=("se", lambda x: np.sqrt(x.mean())),
                                  sse_share=("se", "sum"))
    out["sse_share"] = out.sse_share / out.sse_share.sum()
    return out


surge_err = lyft_error_by_surge(table2, val_pred)
print(f"\nLyft validation error by surge status ({FINAL_NAME}):\n", surge_err.round(3).to_string())
surge_err.to_csv(f"{OUT}/val_lyft_error_by_surge.csv")

"""## **Part 6: Which Feature Groups Improve Price Prediction?**

### 6.1 Remove one group at a time, separately for each platform

The full model is the final per-platform specification. Each reduced model drops one group (and the
interaction if it involves that group) and is refit on the same development quotes. The change is
**RMSE without the group minus RMSE with all groups**, in dollars; positive means the group helped,
given the other inputs. Each interval is listed with the four single-day changes and the rows per
date; changes under one cent are flagged as practically negligible however narrow their interval.
The last columns give the Lyft minus Uber difference in each change, with a paired interval. A
`status` of "unresolved" means the interval includes zero: the data do not settle the difference,
which is not the same as showing the platforms are equal. Recorded surge is Lyft-only, so it is
reported beside the platform comparison but never compared across platforms.
"""

section("F. FEATURE-GROUP ABLATION")


def run_ablation(train, evalset, eval_dates, draws, interaction=FINAL_INTERACTION, per_platform=True):
    ev = evalset[["date", "cab_type", "price"]].copy()
    ev["full"] = ols(ALL_GROUPS, interaction, per_platform).fit(train, train.price).predict(evalset)
    for g in GROUPS:
        keep = tuple(x for x in ALL_GROUPS if x != g)
        ev[g] = ols(keep, interaction, per_platform).fit(train, train.price).predict(evalset)
    rows, boots = [], {}
    for plat, q in ev.groupby("cab_type"):
        t = day_sse(q, ["full", *GROUPS], eval_dates)
        b_full = boot_rmse(t, "full", draws)
        full = rmse(q.price, q.full)
        for g in GROUPS:
            d = boot_rmse(t, g, draws) - b_full
            boots[(plat, g)] = d
            daily = np.sqrt(t[f"sse_{g}"] / t.n) - np.sqrt(t["sse_full"] / t.n)
            delta = rmse(q.price, q[g]) - full
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"platform": plat, "group": g, "full_rmse": full, "delta_rmse": delta,
                         "ci_low": lo, "ci_high": hi, "pct_of_full": 100 * delta / full,
                         "interval_excludes_0": bool(lo > 0 or hi < 0),
                         "under_1_cent": bool(abs(delta) < 0.01),
                         "single_day_deltas": ", ".join(f"{x:+.4f}" for x in daily),
                         "rows_per_day": ", ".join(str(int(n)) for n in t.n),
                         "status": verdict(lo, hi)})
    out = pd.DataFrame(rows)
    out["rank"] = out.groupby("platform").delta_rmse.rank(ascending=False).astype(int)
    diff = []
    for g in GROUPS:
        d = boots[("Lyft", g)] - boots[("Uber", g)]
        point = (out.query("platform == 'Lyft' and group == @g").delta_rmse.item()
                 - out.query("platform == 'Uber' and group == @g").delta_rmse.item())
        lo, hi = np.percentile(d, [2.5, 97.5])
        diff.append({"group": g, "lyft_minus_uber": point, "ci_low": lo, "ci_high": hi, "status": verdict(lo, hi)})
    return out.sort_values(["platform", "rank"]), pd.DataFrame(diff)


def platform_summary(gap, label):
    """One line on the Lyft-minus-Uber comparison, with the Lyft-only surge field beside it."""
    n_open = int(gap.status.str.startswith("unresolved").sum())
    print(f"{label}: {n_open} of {len(gap)} Lyft-minus-Uber differences are unresolved (interval includes zero). "
          f"Recorded surge multipliers above one appear only for Lyft ({int(byp.loc['Lyft', 'surge_n']):,} Lyft vs "
          f"{int(byp.loc['Uber', 'surge_n']):,} Uber quotes on dev+val dates), so surge cannot be compared across platforms.")


ablation, platform_gap = run_ablation(dev, val, VAL_DATES, VAL_DRAWS)
show(ablation.round(4))
show(platform_gap.round(4))
platform_summary(platform_gap, "Validation")
ablation.to_csv(f"{OUT}/val_ablation_per_platform.csv", index=False)
platform_gap.to_csv(f"{OUT}/val_ablation_platform_gap.csv", index=False)

# For comparison with the draft: the same ablation with the pooled additive model.
ablation_pooled, _ = run_ablation(dev, val, VAL_DATES, VAL_DRAWS, interaction=False, per_platform=False)
show(ablation_pooled[["platform", "group", "delta_rmse", "ci_low", "ci_high", "single_day_deltas"]].round(4))
ablation_pooled.to_csv(f"{OUT}/val_ablation_pooled_additive.csv", index=False)

"""### 6.2 Key figure

Change in validation RMSE per group and platform. The horizontal axis is symmetric-log: linear
within ±1 cent (shaded) and logarithmic beyond, so ride type (dollars) and weather (fractions of a
cent) fit on one axis.
"""

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"


def ablation_figure(abl, title, path, period="validation", note=None):
    order = list(abl.query("platform == 'Uber'").sort_values("rank").group)   # Uber order on both panels
    days_all = np.concatenate([[float(x) for x in s.split(",")] for s in abl.single_day_deltas])
    lo = min(abl.ci_low.min(), days_all.min())
    hi = max(abl.ci_high.max(), days_all.max())
    x_lo, x_hi = min(lo * 1.5, -0.02), max(hi * 1.6, 0.02)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
    for ax, plat in zip(axes, ["Uber", "Lyft"]):
        pts = abl[abl.platform == plat].set_index("group").loc[order]
        y = np.arange(len(order))
        ax.axvspan(-0.01, 0.01, color="#f2f2f2", zorder=0, lw=0)
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        for yi, g in zip(y, order):
            days = np.array([float(x) for x in pts.loc[g, "single_day_deltas"].split(",")])
            ax.scatter(days, np.full(len(days), yi + 0.22), s=14, facecolor="white", edgecolor=MUTED,
                       lw=1, zorder=2)
        ax.hlines(y, pts.ci_low, pts.ci_high, color=BLUE, lw=2, zorder=3)
        ax.scatter(pts.delta_rmse, y, s=50, color=BLUE, edgecolor="white", lw=2, zorder=4)
        ax.set_xscale("symlog", linthresh=0.01, linscale=0.6)
        ax.set_xlim(x_lo, x_hi)
        ticks = [t for t in [-10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10] if x_lo <= t <= x_hi]
        ax.set_xticks(ticks, [("-" if t < 0 else "") + (f"${abs(t):g}" if abs(t) >= 1 else
                              f"${abs(t):.2f}" if t else "0") for t in ticks])
        ax.set_yticks(y, order)
        ax.tick_params(axis="y", length=0)
        ax.set_title(plat, loc="left", fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.set_xlabel(f"Increase in {period} RMSE when the group is removed", fontsize=9, color=INK)
    axes[0].set_ylabel("Feature group removed", fontsize=9, color=INK)
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker="o", color=BLUE, markeredgecolor="white", markersize=7, lw=2,
                      label=f"All {period} dates, with 95% day-block interval"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=MUTED,
                      markersize=5, label=f"Single {period} date"),
               plt.Rectangle((0, 0), 1, 1, color="#f2f2f2", label="Under one cent")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.04))
    if note:
        fig.text(0.5, -0.09, note, ha="center", fontsize=8.5, color=INK, style="italic")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()


ablation_figure(ablation, f"Change in RMSE when each feature group is removed ({FINAL_NAME}, validation Dec 12-15)",
                f"{OUT}/fig_ablation_validation.png")

"""## **Part 7: Final Test Evaluation (run once)**

Frozen on 2026-11-30 before scoring: per-platform OLS + ride type x distance as the full model
(interaction chosen by development CV), the five groups above, Dec 12 kept as its own bootstrap day,
and the reporting plan in Parts 4-6. The test dates were then scored once. Every model is refit on development plus validation dates and scored on December
16-18 with the same functions used above. With three test dates (one ending at 14:15) only ten
distinct day-resamples exist. Resampling three days cannot reliably capture broader day-to-day
variation, even with more than 100,000 test quotes, so every test interval is a rough guide.
"""

if SCORE_TEST:
    section("G. FINAL TEST (Dec 16-18) - scored once")
    trainval = pd.concat([dev, val])
    test_draws = np.random.default_rng(SEED).integers(0, len(TEST_DATES), size=(N_BOOT, len(TEST_DATES)))
    print("test rows per date:", test.groupby("date").size().to_dict())
    print(f"NOTE: only {len(TEST_DATES)} test dates. Day-block intervals resample these dates alone, so they cannot "
          f"reliably capture broader day-to-day variation, even with {len(test):,} quotes.")
    table2_test, test_pred = model_table(trainval, test, TEST_DATES, test_draws)
    show(table2_test.round(3))
    table2_test.to_csv(f"{OUT}/table2_test_models.csv", index=False)
    surge_err_test = lyft_error_by_surge(table2_test, test_pred)
    print("Lyft test error by surge status:\n", surge_err_test.round(3).to_string())
    surge_err_test.to_csv(f"{OUT}/test_lyft_error_by_surge.csv")
    ablation_test, gap_test = run_ablation(trainval, test, TEST_DATES, test_draws)
    show(ablation_test.round(4))
    show(gap_test.round(4))
    platform_summary(gap_test, "Test")
    ablation_test.to_csv(f"{OUT}/test_ablation_per_platform.csv", index=False)
    gap_test.to_csv(f"{OUT}/test_ablation_platform_gap.csv", index=False)
    ablation_figure(ablation_test, f"Change in RMSE when each feature group is removed ({FINAL_NAME}, test Dec 16-18)",
                    f"{OUT}/fig_ablation_test.png", period="test",
                    note="Only three test days: intervals cannot reliably capture broader day-to-day variation.")
else:
    print("Test dates not scored. Set SCORE_TEST = True once, after the analysis is frozen.")

"""## **Part 8: Notes for the write-up**

All numbers come from the files in `outputs/`; earlier text quoting $2.975 or $5.66/$5.91 came from
the shuffled-timestamp file and should be replaced. Points to cover: the timestamp check (Section
2.2), partial dates (Dec 12 is 90 minutes), the Lyft-only surge field and its share of Lyft error
(Section 5.2), repeated quotes, one city over three weeks, and that drop-one changes measure
predictive contribution given the other groups, not causal effects. Describe ridge-OLS and
Lyft-Uber differences whose intervals include zero as unresolved, not as ties, and keep the
three-test-day limitation beside every test interval.
"""
