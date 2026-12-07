# Narration script (FiniteRank)

## WHY

A spatial forecast test can look calibrated in aggregate while failing item by item.
At EarthquakeNPP's 10,000-catalog budget, pyCSEP and a calibrated repair pass almost the same number of tests: 874 versus 876.
Yet they flip 64 individual verdicts in opposite directions.
Modern earthquake forecasts simulate thousands of synthetic catalogs, and pyCSEP asks whether the observed catalog looks like one of them.
When the test itself is biased, sound forecasts get discredited and real misses go unnoticed.

## WHAT

Even when the forecast is exact, native rejection swings from 0% to 68.8% across budgets and spatial concentration.
At 10,000 catalogs, a correct uniform forecast is still rejected 22.2% of the time at the nominal 5% level.

## HOW

We traced the exact pyCSEP implementation, matching 46,000 panels and all 980 benchmark verdicts, to three mechanisms.
First, in-sample reuse: simulated catalogs count themselves in the fitted density, shifting reference scores upward.
Second, event removal: observed events in unsampled cells are silently deleted, leaving up to 74% of sparse tests invalid.
Third, unrandomized ties: at daily rates, an inclusive tie rule decides most outcomes, swinging rejection from 0% to 91.7%.
One proportional limit law combining all three terms predicts all 32 exact-tie null rates within 1.1 percentage points, with zero fitted constants.

## FIX

The repair treats the observation symmetrically with the simulated bank.
An independent split fits on one half and ranks on the other; symmetric leave-one-out scores every catalog against the rest in one linear pass.
Both retain all events, support exact-count stratification when count laws misspecify, and use exact-rational three-valued verdicts to separate ties from passes.

## RESULTS

Across 92,000 frozen panels, both repairs stay calibrated between 4.72% and 5.20%; we also expose a reverse size gradient in pooled LOO Brier that exact-count fixes.
At 10,000 catalogs on California ETAS, retaining unsupported events raises lower-tail rejections from 42 to 126, with all 84 added rejections inside the 130-test removal subset.
Under EarthquakeNPP's two-tail rule, 30 to 64 verdicts flip across smoothing tau and Brier, while all log and split flips fall on the 98 regular dates.
On a prespecified 196-day Italian quadtree holdout, exact-count is minus 2.64 percentage points versus pooled, ruling out our plus 5 point target while doubling abstention.
Yet on active days with at least three events, exact-count recovers detection from 0.33% to 11.99%, while same-grid real California verdicts change on only 1 of 90 days.

## TRANSFER

Across seven PyOD anomaly detectors, severe self-kernel collapse is isolated to KDE—plus 49.4 percentage points on Landsat and 88.3% on Shuttle—matching PCA-projected digits.
We also quantify transductive batch collapse in PyOD ECOD, where mixed anomaly batches crush false rejection to 0% and 1.55% until single-point scoring restores calibration.

## LIMITS

Key boundaries: exact-count tolerates wrong count laws, whereas pooled Brier and hybrid bins require within-stratum exchangeability; small matching windows add threshold variance.
Same-grid real-day verdict changes remain modest, the 9-day SMASH comparison is inconclusive, and all claims concern evaluation rules rather than forecast superiority.

## TAKEAWAY

In practice: never score references in sample, retain unsupported events, use exact-count when count models may misspecify, and apply inductive split-rank to continuous cutoffs.
FiniteRank ships these finite-sample repairs as a zero-dependency Python package with offline-verified reproducibility.
