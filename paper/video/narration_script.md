# Narration script (V33 / FiniteRank v0.3.0)

## WHY

When spatial support is sparse, a rank test can lose precisely the cases a calibrated alternative would reject.
At 10,000 California catalogs per day, native pyCSEP passes 874 targets and leave-one-out passes 876, yet they flip 64 individual verdicts oppositely.
On identical neural point-process draws, refining the grid lifts invalidity from 1 to 250 of 3,988 targets—absorbing 207 of 216 leave-one-out rejections under the null.
Across earthquake forecasts, anomaly detection, and neural posterior inference, a finite reference bank often defines both the score and its comparison distribution.
One rank-symmetry criterion unifies all three domains: can the target trade places with a reference without changing how either is scored?

## MECHANISMS

Even when the forecast generates the data exactly, native spatial rejection swings from 0% to 68.8% across budgets and spatial concentration.
At 10,000 catalogs, a correct uniform forecast is still rejected 22.2% of the time at nominal 5%, while sparse grids leave up to 74% of targets invalid.
Breaking rank symmetry produces four distinct failure modes with sharply different scaling as bank size grows.
Mode I is fitting-role asymmetry: references count themselves in the fitted density, inflating scores at rate O of 1 over M.
Mode II is support filtering and unrandomized ties: dropping unsupported events and inclusive tie rules dominate sparse grids in the proportional limit.
Modes IIIa and IIIb persist at order 1 even with separate training data: transductive query batches in PyOD and mismatched input standardization in neural SBI.

## THEORY

Theorem 1 derives a proportional limit with zero fitted constants that predicts all 32 exact-tie null rates within 1.1 percentage points.
For exchangeable catalogs, Theorem 2 measures missing support directly from one reference bank, and our bank-only inequality certifies when pooled leave-one-out puts unsupported catalogs in the lowest ranks.

## REPAIR

Restoring rank symmetry requires scoring every target and reference interchangeably while retaining all observed events.
Symmetric leave-one-out computes smoothed log or bounded Brier scores in linear time; Proposition 6 merges deficient count runs into contiguous feasible strata with zero small-stratum abstention.
Exact-rational three-valued verdicts eliminate floating-point boundary drift, cleanly separating rejections, passes, and abstentions.

## EARTHQUAKES

Across 92,000 frozen synthetic panels, both independent split and symmetric leave-one-out stay calibrated between 4.72% and 5.20% with zero invalid targets.
On 10,000-catalog California ETAS, retaining unsupported events adds 84 rejections—all in the 130-test removal subset—producing 30 to 64 opposite two-tail flips across smoothing choices and Brier.
On fine-grid Italian neural STPP draws, exact-count leave-one-out removes pooled singleton bias, yet native invalidity still excises 58.7% of expected lower-tail rejections—100% of single-event targets.
In a post-hoc audit on known spatially misspecified ETAS forecasts, applying the native validity mask at matched 5% null erases 3.6 to 65.6 percentage points of power in 15 of 16 cells.
On our prespecified 196-day Italian quadtree holdout, matched exact-count minus pooled is minus 2.64 percentage points, missing the plus 5 point target while lifting active-day detection from 0.33% to 11.99%.
Proposition 6 contiguous hybrid bins eliminate small-stratum abstention at 4.92% null and give plus 2.86 percentage points post hoc at equal 5% realized null; real 10k California days change on just 1 of 90 pairs.

## ML TRANSFER

In PyOD 3.6.9 across 5 tabular cohorts and 150 fits, equal-batch peer composition flips 17.4% of DIF, 4.0% of ECOD, and 7.4% of COPOD anomaly verdicts.
Exact two-times query duplication isolates the mechanism: zero flips for DIF versus 3.98% for ECOD and 5.84% for COPOD from train-plus-query CDF weighting—while pointwise wrappers achieve zero flips across all six contexts.
In neural simulation-based inference across 160 five-seed models and 840,000 paired evaluations—80 MDNs and 80 rational-quadratic neural spline flows—cross-standardization mismatch dominates both families by 40 to 50 percentage points.
Matched neural nulls return to 5.05% and 5.09%, spline flows attenuate dispersion and lift holdout calibration from 3.92% to 4.67%, and exact discrete-null SBC removes naive equal-bin chi-squared inflation.

## LIMITS

All theoretical guarantees assume exchangeability; post-hoc audits are labeled explicitly alongside our prespecified Italian miss, unlicensed SMASH assets are never redistributed, and every claim audits evaluation rules rather than ranking models.

## TAKEAWAY

In practice: audit rank symmetry across fitting, support, query batches, and standardization—using FiniteRank v0.3.0's pure-stdlib core, singleton diagnostics, feasibility bins, and pointwise ECOD and COPOD scorers.
Code, signed preprint, and offline verification scripts are available at FiniteRank on GitHub under MIT and CC BY 4.0 licenses.
