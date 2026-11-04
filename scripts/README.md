# Scripts

Run everything from the repository root. [docs/reproducing.md](../docs/reproducing.md)
says which scripts and config produce each reported result.

The folder is flat on purpose. Runners import each other by module name, and the seed
record and adapter name or hash several of these paths, so moving a file would break the
evidence chain.

## Same-panel experiment

- `same_panel_adapter.py`: entry point; runs the frozen runner with a recorded runtime budget
- `run_catalog_same_panel_repair.py`: frozen runner, pinned by hash; do not run it directly
- `summarize_catalog_same_panel_repair.py`: post-hoc summary of the reported 2026-10-30 run
- `build_prior_seed_set.py`: packs the earlier runs' formal seeds for the collision check
- `build_r18_same_panel_tables.py`: tables and number macros
- `plot_r18_same_panel_decomposition.py`: null rejection by arm

## Budget sweep and sensitivity

- `run_catalog_calibration.py`, `run_catalog_10000_budget_v2.py`: budget sweep
- `run_catalog_power_curve.py`: exploratory sensitivity curve
- `plot_r18_budget_sweep.py`: budget-sweep figure
- `run_catalog_smoothing_resolution.py`, `build_smoothing_resolution_table.py`: pseudocount and grid resolution

## Native test and theory

- `check_native_reimplementation.py`: independent re-implementation of the pyCSEP test
- `native_limit_theory.py`, `native_exact_ties.py`, `build_theory_table.py`: limit law
- `audit_pl_test.py`, `audit_magnitude_test.py`: exploratory PL and M audits
- `pycsep_issue_repro.py`: minimal reproduction, needs pyCSEP only

## Real forecasts

- `run_native_forecast.py`, `run_native_forecast_v2.py`: one complete 24-hour forecast
- `run_native_daily_forecast.py`, `run_native_daily_matrix.py`: registered daily forecasts
- `evaluate_native_catalogs.py`, `evaluate_native_daily.py`: score banks and real days
- `score_native_banks_repairs.py`, `score_etas_replicates.py`: repair arms and replicated nulls
- `run_long_window_etas.py`, `score_long_window_etas.py`, `build_long_window_table.py`: long windows
- `run_italy_etas.py`: second-region forecasts

## Benchmark scale and other forecast families

- `run_benchmark_scale_etas.py`, `score_benchmark_scale_etas.py`, `build_benchmark_scale_table.py`: 10,000 catalogs per day
- `predict_benchmark_shape_rate.py`, `build_shape_prediction_assets.py`: shape estimates, not measurements

## Known-wrong forecasts

- `run_wrong_forecast_audit.py`, `run_wrong_forecast_audit_v2.py`, `build_wrong_forecast_table.py`

## Beyond seismology

- `run_generative_kde_check.py`, `build_generative_kde_table.py`: needs scikit-learn

## Evidence and figures

- `build_evidence_manifest.py`: build or verify the SHA-256 evidence manifest
- `build_preprint_figures.py`: preprint evidence figures
