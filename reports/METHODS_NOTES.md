# Defending the methodological choices (checkpoint, Nov 9 2026)

**Why the .txt ride file, not the .csv?** Both files hold identical values in every column except `time_stamp`. In the .txt, 98.2% of timestamps belong to one route and platform, as expected when the scraper queried one route at a time. In the .csv that figure is 4.3%, and 1,160 rows duplicate the same (timestamp, route, product). Lyft surge on the same pickup area five minutes later has a lag-1 autocorrelation of 0.70 in the .txt and 0.02 in the .csv. Surge really does persist for minutes, so that second test is decisive: the .csv timestamps behave as if shuffled. Still confirm against a fresh Kaggle download.

**Why split by calendar date?** Each route × product is quoted ~740 times, so near-identical quotes are minutes apart. A random split puts them on both sides of the split, and the model is scored on what it effectively memorised. Using the same pipeline on the same non-test rows, a random split gives RMSE 2.91 and the chronological split gives 3.90.

**Why 11/4/3 dates?** There are 18 dates with gaps. Dec 16–18 forms the last contiguous block and becomes the untouched test set. Dec 12–15 is validation (four dates, three of them full days). Everything earlier is development, including the partial days on Dec 4 and Dec 9. The proportions are roughly 63/20/17%.

**Why expanding-window CV with 2-date blocks?** Each fold trains only on dates before its validation block, which mimics deployment. Three folds is the most the 11 development dates support while keeping five or more training dates in the first fold.

**Why Boston local time for dates and hour?** Demand follows local clocks. With UTC dates, evening quotes would land on the next "day".

**Why is surge_multiplier excluded?** Price is computed with surge as an input, so including it lets the model partly reconstruct the target. It is also Lyft-only.

**Why drop cab_type?** Product name determines platform exactly, so cab_type adds a perfectly collinear column. It is still used to report results per platform.

**Why a backward as-of weather join with 2 h tolerance?** The join only uses readings taken at or before the quote, so there is no future information. The 2 h cap stops stale readings from being attached across the Dec 4–9 collection gap. Only 6 quotes fell outside it, and they are median-imputed inside the training fold rather than dropped.

**Why does rain = 0 when blank?** The weather source records rain only when it rains. 86% of readings are blank, which matches Boston conditions in late November and December.

**Why drop-first one-hot for both models?** With an intercept, full one-hot is perfectly collinear for OLS. Using the same design for both models keeps the OLS-vs-Ridge comparison apples-to-apples.

**Why did Ridge lose on validation despite winning in CV?** At α=1000, Ridge shrinks coefficients learned on Nov 25–Dec 9. The validation days have much more Lyft surge (12–17% vs ~5%), so prices run higher, and the shrinkage pulls predictions further from those prices. The paired bootstrap shows Ridge worse in all 2,000 resamples. We report this honestly and keep OLS as the headline.

**Why a paired day-block bootstrap, and why is it rough?** Errors within a day are correlated, so resampling individual rows would make the CI far too narrow. Resampling whole days, using the same draws for both models, respects that correlation and makes the model difference a matched comparison. With 4 days, only 35 distinct resamples exist, so the CI shows day-to-day spread rather than a precise interval.

**Why weren't surge counts reported for the test dates?** Surge is a secondary prediction target, so its test labels stay unseen like the price labels.
