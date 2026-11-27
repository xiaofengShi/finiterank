# Narration script

## WHY

Imagine an earthquake forecast that is exactly right.
A test at the five percent level should reject it five percent of the time.
Yet the standard test rejected one correct forecast twenty-two percent of the time.
Modern forecasts simulate thousands of catalogs, and pyCSEP, the reference tool, asks if the real catalog looks like one of them.
A broken check discredits sound forecasts and falsely reassures.

## WHAT

Across budgets and forecast shapes, its rejection rate runs from zero to sixty-nine percent.
None of that reflects forecast quality.

## HOW

We wrote down exactly what the code computes, and found three mechanisms.
First, reuse: simulated catalogs are scored on a density fitted to themselves, so they look too good.
Second, removal: observed events in unvisited cells are silently deleted, sometimes leaving no result.
Third, ties: at daily rates, an inclusive tie rule decides the outcome.
One limit law with these three terms and no fitted constant predicts all thirty-two null rates within 1.1 points.

## FIX

The repair: treat the observation exactly like a simulated catalog.
A split fits on one half and ranks on the other. A symmetric rank holds out every catalog in turn.
Both smooth instead of deleting, randomize ties, and are exactly valid when the forecast is correct.

## RESULTS

Across ninety-two thousand frozen panels, both stayed between 4.7 and 5.2 percent.
Over 1,420 ETAS days in two regions, they stayed near five percent overall, while the native test was often undefined.
Against a native test tuned to the same size, their edge on displaced forecasts comes mostly from random tie-breaking, but they catch over-concentrated forecasts two to three times as often.
On real days, most symmetric rejections came when the native test gave no result.
At the benchmark's own scale, ETAS passes near nominal only because removal offsets reuse.

## LIMITS

The limits: the guarantee needs a correct forecast, part of the power comes from random tie-breaking, and daily rates limit power.
Our claims concern the test, not any forecasting model.

## SO WHAT

So: never score references in sample, smooth instead of deleting, randomize ties but also report the conservative rank, and report invalid results.
The same failure and repair carry over to a generative model of handwritten digits.
A correct forecast should pass its own test, and now it can.
