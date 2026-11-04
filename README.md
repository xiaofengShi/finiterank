# QuakeRank

Calibrated spatial consistency tests for earthquake forecasts: a drop-in rank repair
for the pyCSEP catalog S-test.

This repository holds the code, frozen protocols and manuscript behind the paper
*A Correct Forecast Can Fail Its Own Test: Diagnosing and Repairing Finite-Simulation
Spatial Consistency Tests for Earthquake Forecasts* (Xiaofeng Shi and Hua Zhou, Beijing
Academy of Artificial Intelligence). The paper shows that pyCSEP's catalog spatial test
does not control its false-rejection rate on finite simulated catalogs — at the
10,000-catalog budget of a recent benchmark it rejects a correct spatially uniform
forecast 22% of the time at a nominal 5% — traces the failure to three mechanisms (the
simulated catalogs are scored against a density fitted on themselves, observed events in
unsampled cells are silently deleted, and an inclusive tie rule decides most outcomes at
daily rates), gives an asymptotic law with those three terms that predicts the frozen
experiment's null rates, and repairs the test with two ranks that carry finite-sample
guarantees (independent split, symmetric leave-one-catalog-out). The same failure and
repair carry over to a non-seismic generative-model check.

## Installation

Python 3.10 or newer:

```bash
pip install -r requirements.txt
```

Results labelled *native* use the pyCSEP catalog spatial statistic. The real-day verdicts
call pyCSEP's own test; the rates on pseudo-observations come from the independent
re-implementation, which reproduces pyCSEP's p-value, status, reference size and
removed-event count on every panel. **pyCSEP 0.6.3 must be supplied by you** (it is not
vendored here):

```bash
pip install -r requirements-native.txt    # or: pip install "pycsep==0.6.3"
```

The reported numbers were produced with 0.6.3, and the native runners refuse any other
installed version. pyCSEP brings its own geospatial dependencies (cartopy, pyproj,
shapely); install them from the same index. Real-forecast experiments additionally need
the public [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP) repository (ETAS
parameters and the ComCat catalog) and the [`etas`](https://github.com/lmizrahi/etas)
package it pins, placed under the runtime folder named in the configs. SMASH forecasts
come from the evidence archive (see Data and evidence): the SMASH implementation and
checkpoint have no redistributable license. The unit tests need none of the above:
`python -m pytest`.

## Reproducing the results

All commands run from the repository root.

### The frozen same-panel experiment (Tables 1–2, Figure 3)

The frozen runner `scripts/run_catalog_same_panel_repair.py` and its config are shipped
byte-identical to the reported run. Run them through the adapter, not directly:

```bash
python scripts/same_panel_adapter.py preflight --output out/preflight   # no pyCSEP needed
python scripts/same_panel_adapter.py qualify   --output out/qualification
python scripts/same_panel_adapter.py run       --qualification out/qualification --output out/formal
```

`scripts/summarize_catalog_same_panel_repair.py` is the post-hoc summary of the reported
2026-10-30 run only (its in-run summary failed on the gate keys); a run through the
adapter writes its own `summary.json`. Run directly, the frozen runner cannot start: its
`formal_compute_deadline_utc` (2026-10-31T16:18:03Z) has passed. The adapter pins the
runner and config hashes and injects only (i) a new runtime budget from
`configs/catalog_same_panel_repair_runtime_budget_20261103_v1.json` (deadline 24 h after
qualification starts; `--workers` and `--deadline-seconds` may change the runtime fields
and are recorded), (ii) the prior-seed record
`data/r18_prior_seeds/prior_formal_seeds_20261103_v1.json` in place of three unbundled
panel files for the seed-collision check (seeds are regenerated from the earlier runners'
frozen enumerators and must match the digest extracted from the original panels), and
(iii) the calibration-gate bounds that the frozen config states only in its `pass_if`
text. Every injection is written to `adapter_receipt.json` in the output folder.
Scenarios, budgets, seeds, arms and the gate are the frozen protocol. The formal matrix is
92,000 panels; it was projected at about 2.9 h on 48 workers.

### Re-scoring at the benchmark's own scale (Appendix)

`scripts/run_benchmark_scale_etas.py` generates the 10,000-catalog banks (resume with
`--workers` within the memory limit), `scripts/score_benchmark_scale_etas.py` scores them
with the native test and both repairs, `scripts/build_benchmark_scale_table.py` writes the
table. Config: `configs/benchmark_scale_etas_round18_v1.json`.

### Shape estimates for other forecast families (Figure 4)

`scripts/predict_benchmark_shape_rate.py` estimates native rejection rates from the shape
of saved ETAS and SMASH catalogs (it reads catalogs and generates none),
`scripts/build_shape_prediction_assets.py` writes the macros, table and figure. Config:
`configs/benchmark_shape_prediction_round18_v1.json`. These are estimates anchored on one
measured model family, not measurements.

### Everything else the paper reports

| Result | Scripts | Config |
|---|---|---|
| Exact re-implementation check (46,000 panels) | `scripts/check_native_reimplementation.py` | earlier panel records (regenerate with the budget-sweep runners) |
| Budget sweep (Figure 1) | `scripts/run_catalog_calibration.py`, `run_catalog_10000_budget_v2.py`, `plot_r18_budget_sweep.py` | `csep_calibration_round18_v1.json`, `catalog_10000_budget_round18_v2.json` |
| Clustered banks and replicated ETAS nulls (Table 3) | `scripts/score_native_banks_repairs.py`, `run_native_forecast_v2.py`, `score_etas_replicates.py` | `native_catalog_matrix_round18_v2.json` |
| Long-window ETAS, 2007–2020 (Table 4) | `scripts/run_long_window_etas.py`, `score_long_window_etas.py`, `build_long_window_table.py` | `long_window_etas_20261030.json` |
| Fourteen real days (Table 6) | `scripts/run_native_daily_forecast.py`, `evaluate_native_daily.py` | `native_daily_round18_v2.json` |
| Second region, Italy 2012–2024 (Table 4) | `scripts/run_italy_etas.py` (download, invert, one), then `run_long_window_etas.py --config`, `score_long_window_etas.py --config` | `second_region_italy_etas_20261031.json`; catalog snapshot in `data/italy/`, download amendment in its receipt |
| Limit law of the native test (Theorem 1, Table 5) | `scripts/native_limit_theory.py`, `native_exact_ties.py`, `build_theory_table.py` | same-panel config and panel records |
| Smoothing and grid resolution (Appendix sensitivity table) | `scripts/run_catalog_smoothing_resolution.py`, `build_smoothing_resolution_table.py` | `catalog_smoothing_resolution_round18_v1.json` |
| Known-wrong forecasts on the long-window banks (Appendix) | `scripts/run_wrong_forecast_audit.py` (v1), `run_wrong_forecast_audit_v2.py` (v2), `build_wrong_forecast_table.py` | `wrong_forecast_audit_round18_v1.json`, `wrong_forecast_audit_round18_v2.json` |
| The test at the benchmark's own scale (Appendix) | `scripts/run_benchmark_scale_etas.py`, `score_benchmark_scale_etas.py`, `build_benchmark_scale_table.py` | `benchmark_scale_etas_round18_v1.json` |
| Shape estimates for other forecast families (Figure 4, Appendix) | `scripts/predict_benchmark_shape_rate.py`, `build_shape_prediction_assets.py` | `benchmark_shape_prediction_round18_v1.json` |
| Generative-model check outside seismology (Appendix) | `scripts/run_generative_kde_check.py`, `build_generative_kde_table.py` (needs scikit-learn) | `generative_kde_check_round18_v1.json` |
| PL and M audits | `scripts/audit_pl_test.py`, `audit_magnitude_test.py` | seeds in the scripts |
| Minimal reproduction (pyCSEP only) | `scripts/pycsep_issue_repro.py` | command-line flags |

## Data and evidence

The signed preprint is `paper/r18_preprint_20261104_v1/manuscript.pdf`; its source tree is
in the same directory, and `PROVENANCE.md` there records what differs from the frozen
anonymous manuscript. The frozen manuscript (`paper/r18_consolidated_20261030_v1/manuscript.tex`)
stays as the byte identity the claim registry binds.

Every quantitative claim in `paper/r18_consolidated_20261030_v1/claims.csv` names its
evidence and protocol files;
`paper/r18_consolidated_20261030_v1/evidence_manifest.json` records the SHA-256 of each.
Result files under `results/runs/` are not shipped in this repository — they are part of
the evidence archive (**DOI: to be added when the archive is published**). Download the
archive, extract it over the repository root, then check byte identity:

```bash
python scripts/build_evidence_manifest.py --verify   # 43/43 after extracting the archive
```

Without the archive the 29 result entries are reported missing; the other 14 files are
shipped here and match.

The frozen protocol configs shipped here match those hashes byte for byte.

The INGV catalog snapshot `data/italy/ingv_catalog_20261031.csv` is bundled because the
INGV service revises its catalog;
`data/italy/ingv_catalog_20261031.receipt.json` records the exact queries. It is released
by INGV under CC BY 4.0 — please cite *ISIDe Working Group (2007), Italian Seismological
Instrumental and Parametric Database (ISIDe), https://doi.org/10.13127/ISIDE*.

## Citation

```bibtex
@misc{shi2026correct,
  title={A Correct Forecast Can Fail Its Own Test: Diagnosing and Repairing
         Finite-Simulation Spatial Consistency Tests for Earthquake Forecasts},
  author={Shi, Xiaofeng and Zhou, Hua},
  year={2026},
  note={Preprint; code, protocols and evidence manifest in this repository}
}
```

## License

Code in this repository: MIT (see `LICENSE`). The manuscript, tables and figures: CC BY 4.0
(see `LICENSE-paper`). Third-party data credits and the upstream sources of the referenced
models (EarthquakeNPP, etas, SMASH, pyCSEP) are listed in `NOTICE`.
