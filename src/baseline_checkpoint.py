# %% [markdown]
# # Which Factors Best Predict Uber and Lyft Prices? — Baseline checkpoint (Nov 9, 2026)
# Kyle & Gioanna. Chronological split, OLS baseline, time-ordered Ridge tuning,
# paired day-block bootstrap, surge audit. The final test period is never scored.
#
# Usage:  python baseline_checkpoint.py --rides cab_rides_1.txt --weather weather.csv --out outputs

# %%
import argparse, codecs, os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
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

# Chronological partition (calendar dates, Boston time). Chosen after counting the dates
# (see Section A); no date appears in more than one partition.
VAL_DATES = ["2018-12-12", "2018-12-13", "2018-12-14", "2018-12-15"]
TEST_DATES = ["2018-12-16", "2018-12-17", "2018-12-18"]   # untouched: never scored here

# Early CV folds (e.g. fold 1 trains on Sun-Thu only) meet unseen day-of-week levels in their
# validation block; OneHotEncoder(handle_unknown="ignore") maps them to the reference level.
# This is expected and documented, so the repeated warning is silenced.
warnings.filterwarnings("ignore", message="Found unknown categories")
pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 200)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rides", default="cab_rides_1.txt")
    p.add_argument("--weather", default="weather.csv")
    p.add_argument("--out", default="outputs")
    # In a notebook, ignore Jupyter's own argv
    return p.parse_args([] if "ipykernel" in sys.modules else None)


def read_any(path):
    """Read CSV that may be UTF-16 (BOM) or UTF-8 with/without BOM."""
    with open(path, "rb") as f:
        head = f.read(4)
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        enc = "utf-16"
    else:
        enc = "utf-8-sig"
    return pd.read_csv(path, encoding=enc)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def section(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


args = parse_args()
os.makedirs(args.out, exist_ok=True)

# %% [markdown]
# ## Task A — Inspect, clean, merge

# %%
section("A. INSPECT RAW DATA")
rides_raw = read_any(args.rides)
weather_raw = read_any(args.weather)
print("rides shape:", rides_raw.shape)
print(rides_raw.dtypes.to_string())
print("\nweather shape:", weather_raw.shape)
print(weather_raw.dtypes.to_string())
merged_already = any(c in rides_raw.columns for c in ["temp", "humidity", "wind", "rain"])
print("\nWeather already merged into rides file?", merged_already)

print("\nMissing values (rides):\n", rides_raw.isna().sum().to_string())
print("\nMissing values (weather):\n", weather_raw.isna().sum().to_string())
print("\nMissing price by platform/product:\n",
      rides_raw[rides_raw.price.isna()].groupby(["cab_type", "name"]).size().to_string())

# %%
section("A. CLEANING")
n0 = len(rides_raw)
log = []
r = rides_raw.copy()

# 1) Target missing. All are Uber 'Taxi' quotes (the API returned no fare). Cannot be a
#    regression target; also no imputation of the target.
m = r.price.isna()
log.append(("price missing (Uber 'Taxi' product returns no fare)", int(m.sum())))
r = r[~m]

# 2) Exact duplicate records (every column identical except the random id).
m = r.drop(columns="id").duplicated(keep="first")
log.append(("exact duplicate quote (all fields equal except id)", int(m.sum())))
r = r[~m]

for reason, k in log:
    print(f"  dropped {k:>7,}  {reason}")
print(f"rows before cleaning: {n0:,}   after: {len(r):,}   dropped: {n0 - len(r):,}")

# Repeated quotes (kept: they are genuine re-quotes at different times, but they explain
# why a random split is optimistic).
key = ["time_stamp", "source", "destination", "product_id", "distance"]
print("\nRemaining rows that share (timestamp, route, product, distance) with another row:",
      int(r.duplicated(key, keep=False).sum()))
rp = r.groupby(["source", "destination", "name"]).size()
print(f"distinct routes: {r.groupby(['source','destination']).ngroups}; "
      f"route x product combos: {len(rp)}; quotes per combo: median {rp.median():.0f}, "
      f"min {rp.min()}, max {rp.max()}")
print(f"distinct (route, product, distance) combos: "
      f"{r.groupby(['source','destination','name','distance']).ngroups:,}")

# %%
section("A. TIME FEATURES AND DATE COVERAGE")
r["ts"] = pd.to_datetime(r.time_stamp, unit="ms", utc=True).astype("datetime64[ns, UTC]")
r["ts_local"] = r.ts.dt.tz_convert(TZ)
r["date"] = r.ts_local.dt.strftime("%Y-%m-%d")
r["hour"] = r.ts_local.dt.hour.astype(str)
r["dow"] = r.ts_local.dt.day_name()
print("earliest quote (UTC):", r.ts.min(), "| (Boston):", r.ts_local.min())
print("latest   quote (UTC):", r.ts.max(), "| (Boston):", r.ts_local.max())
dates = sorted(r.date.unique())
print("distinct calendar dates (Boston time):", len(dates))
cov = (r.groupby("date")
         .agg(weekday=("dow", "first"), rows=("price", "size"),
              uber=("cab_type", lambda s: (s == "Uber").sum()),
              lyft=("cab_type", lambda s: (s == "Lyft").sum()),
              first_quote=("ts_local", lambda s: s.min().strftime("%H:%M")),
              last_quote=("ts_local", lambda s: s.max().strftime("%H:%M"))))
print(cov.to_string())
cov.to_csv(f"{args.out}/date_coverage.csv")
print("\nObservations per platform:\n", r.cab_type.value_counts().to_string())

# %%
section("A. WEATHER MERGE (backward as-of by pickup neighbourhood)")
w = weather_raw.copy()
print("weather duplicates on (location, time_stamp):", int(w.duplicated(["location", "time_stamp"]).sum()))
print("rain missing:", int(w.rain.isna().sum()), "of", len(w),
      "-> recorded only when it rained; treated as 0 inside the pipeline")
w["w_ts"] = pd.to_datetime(w.time_stamp, unit="s", utc=True).astype("datetime64[ns, UTC]")
print("weather range (UTC):", w.w_ts.min(), "to", w.w_ts.max())
print("weather locations == ride sources:", set(w.location) == set(r.source))
wcols = ["temp", "clouds", "pressure", "rain", "humidity", "wind"]
w = w.rename(columns={"location": "source"})[["source", "w_ts"] + wcols].sort_values("w_ts")

r = r.sort_values("ts")
r = pd.merge_asof(r, w, left_on="ts", right_on="w_ts", by="source",
                  direction="backward",            # only readings at/before the quote: no future weather
                  tolerance=WEATHER_TOLERANCE)
lag = (r.ts - r.w_ts).dt.total_seconds() / 60
print(f"rows with a weather reading within {WEATHER_TOLERANCE}: {r.w_ts.notna().sum():,} "
      f"({r.w_ts.notna().mean():.2%}); unmatched: {r.w_ts.isna().sum():,} (kept; imputed in-fold)")
print("age of attached weather reading (minutes):\n", lag.describe().round(1).to_string())
print("unmatched rows by date:\n", r[r.w_ts.isna()].groupby("date").size().to_string())
assert (lag.dropna() >= 0).all(), "future weather leaked"

# %%
section("A. INPUT COLUMNS")
NUM = ["distance", "temp", "clouds", "pressure", "humidity", "wind"]
RAIN = ["rain"]
CAT = ["name", "source", "destination", "hour", "dow"]
GROUPS = {"distance": ["distance"], "ride type": ["name"], "time": ["hour", "dow"],
          "route": ["source", "destination"], "weather": ["temp", "clouds", "pressure", "rain", "humidity", "wind"]}
EXCLUDED = {
    "price": "target",
    "surge_multiplier": "LEAKAGE: multiplies the quoted price (price is computed from it); Lyft-only",
    "id": "random quote identifier",
    "product_id": "1:1 duplicate of `name` (kept `name`)",
    "cab_type": "deterministic function of product `name` (perfectly collinear); used for reporting/stratifying",
    "time_stamp": "raw epoch; used only to derive date/hour/dow and for splitting",
}
print("raw columns:", list(rides_raw.columns))
print("excluded / not used as predictors:")
for k, v in EXCLUDED.items():
    print(f"  {k:<17} {v}")
print("predictor groups:", GROUPS)
print("input columns before encoding:", len(NUM) + len(RAIN) + len(CAT))
r[["price", "surge_multiplier", "cab_type", "name", "date"]].describe(include="all").to_csv(f"{args.out}/clean_summary.csv")

# %% [markdown]
# ## Task B — Chronological split

# %%
section("B. CHRONOLOGICAL SPLIT")
dev_dates = [d for d in dates if d < VAL_DATES[0]]
assert set(dev_dates).isdisjoint(VAL_DATES) and set(VAL_DATES).isdisjoint(TEST_DATES)
assert set(dev_dates) | set(VAL_DATES) | set(TEST_DATES) == set(dates)
r["part"] = np.select([r.date.isin(dev_dates), r.date.isin(VAL_DATES)], ["dev", "val"], "test")
part = (r.groupby("part", sort=False)
          .agg(first_date=("date", "min"), last_date=("date", "max"), n_dates=("date", "nunique"),
               rows=("date", "size")).reindex(["dev", "val", "test"]))
part["pct"] = (part.rows / part.rows.sum() * 100).round(2)
print(part.to_string())
part.to_csv(f"{args.out}/partitions.csv")
print("The split is deterministic (fixed calendar dates); random_state=42 is used only for the bootstrap "
      "and the random-split diagnostic.")

dev = r[r.part == "dev"].copy()
val = r[r.part == "val"].copy()
# The test rows are not used below this line except for row counts above.
del r

# Expanding-window, date-blocked CV inside the development period:
# last 6 development dates are split into 3 consecutive 2-date validation blocks.
tail = dev_dates[-6:]
FOLDS = []
for i in range(3):
    vb = tail[2 * i: 2 * i + 2]
    tr = [d for d in dev_dates if d < vb[0]]
    FOLDS.append((tr, vb))
print("\nTime-ordered CV folds within development period:")
for k, (tr, vb) in enumerate(FOLDS, 1):
    print(f"  fold {k}: train {tr[0]}..{tr[-1]} ({len(tr)} dates, {dev.date.isin(tr).sum():,} rows)"
          f"  -> validate {vb} ({dev.date.isin(vb).sum():,} rows)")

# %% [markdown]
# ## Task C — OLS baseline and Ridge tuned by time-ordered CV

# %%
section("C. MODELS")
X_COLS = NUM + RAIN + CAT


def make_pipe(model):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("rain", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("sc", StandardScaler())]), RAIN),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT),
    ])
    return Pipeline([("pre", pre), ("model", model)])


probe = make_pipe(LinearRegression()).fit(dev[X_COLS], dev.price)
n_enc = probe.named_steps["pre"].transform(dev[X_COLS].head(1)).shape[1]
print(f"encoded predictor columns (fit on development data, drop-first one-hot): {n_enc}")

# CV for OLS (reference) and Ridge over alpha grid
cv_rows = []
for k, (tr, vb) in enumerate(FOLDS, 1):
    a, b = dev[dev.date.isin(tr)], dev[dev.date.isin(vb)]
    cands = [("OLS", None, LinearRegression())] + [("Ridge", al, Ridge(alpha=al)) for al in ALPHAS]
    for name, al, mdl in cands:
        p = make_pipe(mdl).fit(a[X_COLS], a.price).predict(b[X_COLS])
        cv_rows.append({"model": name, "alpha": al, "fold": k, "rmse": rmse(b.price, p), "n": len(b),
                        "sse": float(((b.price - p) ** 2).sum())})
cv = pd.DataFrame(cv_rows)
cv_sum = (cv.groupby(["model", "alpha"], dropna=False)
            .apply(lambda g: pd.Series({**{f"fold{int(f)}": x for f, x in zip(g.fold, g.rmse)},
                                        "mean_fold_rmse": g.rmse.mean(),
                                        "pooled_rmse": np.sqrt(g.sse.sum() / g.n.sum())}),
                   include_groups=False)
            .reset_index())
print(cv_sum.round(5).to_string(index=False))
cv_sum.to_csv(f"{args.out}/ridge_cv.csv", index=False)
ridge_cv = cv_sum[cv_sum.model == "Ridge"]
best_alpha = float(ridge_cv.loc[ridge_cv.mean_fold_rmse.idxmin(), "alpha"])
print(f"\nselected alpha (lowest mean fold RMSE; ties -> first/smallest): {best_alpha:g}")

# %%
section("C. FIT ON FULL DEVELOPMENT PERIOD, SCORE ON VALIDATION PERIOD")
ols = make_pipe(LinearRegression()).fit(dev[X_COLS], dev.price)
ridge = make_pipe(Ridge(alpha=best_alpha)).fit(dev[X_COLS], dev.price)
val["pred_ols"] = ols.predict(val[X_COLS])
val["pred_ridge"] = ridge.predict(val[X_COLS])
dev_ols = rmse(dev.price, ols.predict(dev[X_COLS]))
dev_ridge = rmse(dev.price, ridge.predict(dev[X_COLS]))


def metrics(y, p):
    return {"RMSE": rmse(y, p), "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}


res = {"Linear regression (OLS)": metrics(val.price, val.pred_ols),
       f"Ridge (alpha={best_alpha:g})": metrics(val.price, val.pred_ridge)}
print(f"development (training) RMSE: OLS {dev_ols:.4f}, Ridge {dev_ridge:.4f}")
print(pd.DataFrame(res).T.round(4).to_string())
coef_diff = np.abs(ols.named_steps["model"].coef_ - ridge.named_steps["model"].coef_).max()
print(f"max |coef_OLS - coef_Ridge| = {coef_diff:.6f}")

# per platform (validation)
plat = []
for cab, g in val.groupby("cab_type"):
    for mname, col in [("OLS", "pred_ols"), ("Ridge", "pred_ridge")]:
        plat.append({"platform": cab, "model": mname, "n": len(g), **metrics(g.price, g[col])})
plat = pd.DataFrame(plat)
print("\nvalidation metrics by platform (same pooled model):\n", plat.round(4).to_string(index=False))
plat.to_csv(f"{args.out}/val_by_platform.csv", index=False)

# %% [markdown]
# ## Task D — Paired day-block bootstrap on validation predictions

# %%
section("D. PAIRED DAY-BLOCK BOOTSTRAP")
val["se_ols"] = (val.price - val.pred_ols) ** 2
val["se_ridge"] = (val.price - val.pred_ridge) ** 2
day = val.groupby("date").agg(n=("price", "size"), sse_ols=("se_ols", "sum"), sse_ridge=("se_ridge", "sum"))
day["rmse_ols"] = np.sqrt(day.sse_ols / day.n)
day["rmse_ridge"] = np.sqrt(day.sse_ridge / day.n)
print("per-day validation RMSE:\n", day[["n", "rmse_ols", "rmse_ridge"]].round(4).to_string())
day.to_csv(f"{args.out}/val_rmse_by_day.csv")

rng = np.random.default_rng(SEED)
D = len(day)
idx = rng.integers(0, D, size=(N_BOOT, D))           # same day draws for both models (paired)
n = day.n.values[idx].sum(1)
b_ols = np.sqrt(day.sse_ols.values[idx].sum(1) / n)
b_ridge = np.sqrt(day.sse_ridge.values[idx].sum(1) / n)
b_diff = b_ridge - b_ols
ci = lambda x: np.percentile(x, [2.5, 97.5])
n_unique = len({tuple(sorted(row)) for row in idx})
print(f"{N_BOOT} resamples of {D} validation days (seed {SEED}); distinct day-multisets drawn: {n_unique}")
print("OLS   RMSE 95% CI:", ci(b_ols).round(4))
print("Ridge RMSE 95% CI:", ci(b_ridge).round(4))
print("Ridge - OLS RMSE difference 95% CI:", ci(b_diff).round(6),
      f"| share of resamples where Ridge is better: {(b_diff < 0).mean():.3f}")

table = pd.DataFrame([
    {"Model": "Linear regression (OLS, course baseline)", "Validation RMSE": res["Linear regression (OLS)"]["RMSE"],
     "MAE": res["Linear regression (OLS)"]["MAE"], "R2": res["Linear regression (OLS)"]["R2"],
     "95% RMSE CI": f"[{ci(b_ols)[0]:.3f}, {ci(b_ols)[1]:.3f}]"},
    {"Model": f"Ridge regression (alpha={best_alpha:g})", "Validation RMSE": res[f"Ridge (alpha={best_alpha:g})"]["RMSE"],
     "MAE": res[f"Ridge (alpha={best_alpha:g})"]["MAE"], "R2": res[f"Ridge (alpha={best_alpha:g})"]["R2"],
     "95% RMSE CI": f"[{ci(b_ridge)[0]:.3f}, {ci(b_ridge)[1]:.3f}]"},
])
print("\n", table.round(4).to_string(index=False))
table.to_csv(f"{args.out}/results_table.csv", index=False)

# %%
section("D2. DIAGNOSTIC: random 80/20 split on development+validation rows only (test excluded)")
# Shows how much a random split flatters the same OLS pipeline when near-identical repeated
# quotes land on both sides. Not a reported result for the checkpoint.
from sklearn.model_selection import train_test_split
dv = pd.concat([dev, val]).reset_index(drop=True)
tr_i, te_i = train_test_split(np.arange(len(dv)), test_size=0.2, random_state=SEED)
p = make_pipe(LinearRegression()).fit(dv.iloc[tr_i][X_COLS], dv.iloc[tr_i].price).predict(dv.iloc[te_i][X_COLS])
print("random-split OLS:", {k: round(v, 4) for k, v in metrics(dv.iloc[te_i].price, p).items()})

# %% [markdown]
# ## Task E — Surge audit (development + validation dates only; test labels withheld)

# %%
section("E. SURGE AUDIT (dev + validation dates; test-period labels not inspected)")
s = pd.concat([dev, val])
s["surge_flag"] = s.surge_multiplier > 1
print("surge_multiplier values by platform:\n",
      s.groupby("cab_type").surge_multiplier.value_counts().sort_index().to_string())
tot = int(s.surge_flag.sum())
print(f"\nsurge-positive: {tot:,} of {len(s):,} ({tot/len(s):.2%})")
byp = s.groupby("cab_type").surge_flag.agg(surge_n="sum", n="size")
byp["pct"] = (byp.surge_n / byp.n * 100).round(3)
print(byp.to_string())
byd = s.pivot_table(index="date", columns="cab_type", values="surge_flag", aggfunc=["sum", "size"])
byd.columns = [f"{c}_{'surge' if a == 'sum' else 'n'}" for a, c in byd.columns]
byd["Lyft_pct"] = (byd.Lyft_surge / byd.Lyft_n * 100).round(2)
byd["part"] = np.where(byd.index.isin(VAL_DATES), "val", "dev")
print("\n", byd.to_string())
byd.to_csv(f"{args.out}/surge_by_date.csv")
print("\nLyft surge by product:\n",
      s[s.cab_type == "Lyft"].groupby("name").surge_flag.agg(["sum", "size", "mean"]).round(4).to_string())
print("\nDone.")
