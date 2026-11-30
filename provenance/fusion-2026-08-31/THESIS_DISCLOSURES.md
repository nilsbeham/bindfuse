# Disclosures accompanying the ensemble results

## Predictions are compressed relative to the true affinity range

The combined prediction correlates with the experimental value but spans a
narrower range than the data:

| | test |
|---|---|
| sd of the experimental labels | 1.600 pAff |
| sd of the Method 1 predictions | 0.801 pAff |
| spread ratio | 0.500 |
| slope of truth regressed on prediction | 1.145 |
| MAE | 1.070 pAff = 1.46 kcal/mol |

The predictions therefore pull toward the middle of the distribution: a complex
whose true pAff is 9 is predicted at roughly 7.5, and one at 4 is predicted at
roughly 5.5. Ordering is preserved (which is what the reported Pearson and
Spearman coefficients measure), but the absolute values understate how strong
the strongest binders are and how weak the weakest are.

This is expected: averaging several imperfect predictors cancels their
independent errors and, with them, part of the true signal, so the average is
necessarily less variable than the quantity it estimates. It is not a defect of
the combination, but it means the reported MAE of 1.46 kcal/mol must not be read
as a calibrated error on an individual complex. Any downstream use requiring
absolute affinities (rather than a ranking) would need an explicit calibration
step, fitted on validation, that restores the dynamic range at the cost of a
larger mean absolute error.

## The effective sample size is smaller than the number of rows

Measurements are grouped into assays, and measurements from one assay share a
target, a protocol and an experimental batch, so they are not independent
observations. The 675 test rows are distributed very unevenly:

| | test |
|---|---|
| rows | 675 |
| distinct assays | 320 |
| assays contributing exactly one row | 222 |
| rows in the ten largest assays | 228 (33.8%) |
| largest single assay | 41 rows |

The information content is therefore closer to the 320 assays than to the 675
rows, and a confidence interval computed by resampling rows would be too narrow.
Every interval reported here comes from an assay-clustered bootstrap: assays,
not rows, are resampled with replacement, so the correlation between rows of the
same assay is preserved in the resample.

The resulting intervals are wide, and each point estimate is reported with its
interval rather than alone:

| subset | n | Pearson r | 95% CI |
|---|---|---|---|
| all | 675 | 0.5730 | [0.442, 0.679] |
| linear | 622 | 0.5943 | [0.460, 0.699] |
| cyclic | 53 | 0.4346 | [0.080, 0.674] |
| canonical | 446 | 0.4287 | [0.254, 0.569] |
| non-canonical | 229 | 0.7037 | [0.379, 0.846] |

The cyclic subset in particular rests on 53 rows and its interval spans almost
0.6, so the point estimate of 0.435 should not be compared against another
method's point estimate without reference to the interval. Comparisons between
combiners are made with a *paired* assay-clustered bootstrap, in which both
methods are evaluated on the same resample, which removes the shared variation
in the test draw and gives a much tighter interval on the difference than the
two separate intervals would suggest.
