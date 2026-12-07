# Reproducibility and Reuse Guide (Signed V20 Preprint)

This guide accompanies the signed V20 preprint of *How Reference Reuse and Event Removal Shape Earthquake Forecast Evaluation* (Xiaofeng Shi and Hua Zhou, Beijing Academy of Artificial Intelligence). The public repository (`https://github.com/xiaofengShi/finiterank`) ships the lightweight pure-stdlib evaluation package (`finiterank.spatial_rank`, MIT License), core audit/figure scripts, attributed data, and this signed V20 manuscript (`paper/v20_preprint/`, CC BY 4.0); the accompanying offline verification archive pairs the identical standalone module (`src/spatial_rank.py`) with frozen raw banks and SHA-256 receipts referenced in Appendix N.

## 1. Standalone installation and minimal usage

Install `finiterank` with zero mandatory third-party dependencies (exact rational three-valued rules use only the Python standard library; numerical scoring lazily imports NumPy and accepts either dense 2D arrays or SciPy sparse matrices):

```sh
# From the public repository root:
python3 -m pip install -e .
# Or offline inside the standalone V20 verification supplement archive:
python3 -m pip install --no-deps --no-build-isolation .
```

Minimal catalog evaluation and anomaly-cutoff calibration example (using `finiterank.spatial_rank` in this repository, or `import spatial_rank as sr` inside the standalone verification archive):

```python
import numpy as np
import finiterank.spatial_rank as sr

# Stack simulated reference catalogs (rows 0..2K-1) and observed catalog (last row)
catalogs = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=int)

# 1) Permutation-equivariant leave-one-out scores: smoothed log (tau=1) or bounded Brier (tau=0)
log_scores, sizes = sr.loo_scores(catalogs, tau=1.0)
brier_scores, _ = sr.loo_brier_scores(catalogs)

# 2) Stratified randomized rank (m_min=None: pooled; m_min=1: exact-count; hybrid_exact_max=2, m_min=100: hybrid)
rank = sr.stratified_rank(log_scores, sizes, uniform=0.37, m_min=1)

# 3) Exact rational three-valued verdict & abstention attribution (stdlib Fractions)
verdict = sr.classify_three_valued(rank, cutoff=0.025, two_sided=True, inclusive=True)
cause = sr.classify_abstention_cause(rank, cutoff=0.025, two_sided=True, inclusive=True)

# 4) Inductive anomaly-detector calibration (e.g., PyOD KDE/GMM; use single-point scoring for transductive ECOD)
cal_out = sr.split_rank(cal_scores=[0.1, 0.4, 0.9], test_scores=[1.2, 0.2], alpha=0.05)
```

For pyCSEP `CatalogForecast` objects, convert each catalog to its gridded spatial count row (`c.spatial_counts()`) and stack simulated references above the observed catalog (`np.vstack([ref_rows, obs_row])` or `scipy.sparse.vstack`) before passing to `sr.loo_scores` or `sr.loo_brier_scores`.

## 2. Standard-library integrity check (zero third-party deps)

From the offline verification archive root:

```sh
python3 -S scripts/verify_artifact.py --index-only
```

Verifies every SHA-256 entry in `artifact-index.json`, the Bayliss archival receipt, and exact-integer `spatial_rank` parity across all 5,820 Italian archive records (including Italy day 5019 inclusive vs. strict and two-sided $a=1/2$) without importing NumPy or SciPy.

## 3. Ten-day raw-catalog smoke check and unit tests

```sh
python3.10 -m venv .quick
.quick/bin/python -m pip install -r paper/v20_preprint/requirements-test.txt
.quick/bin/python -m pytest -q
.quick/bin/python scripts/verify_artifact.py --quick-python .quick/bin/python
```

(`requirements-test.txt` already includes `-r requirements-quick.txt` plus `pytest` and `scikit-learn`.) This runs the full unit-test suite (including `spatial_rank` boundary and pure-stdlib checks), executes pyCSEP 0.6.3 on 24,096 saved California ETAS catalogs (10 days, 2 budgets, 3 grids), verifies archived historical and clustered receipts, recomputes core audit tables and tolerance-checked receipts, and checks rendered manuscript TeX tables.

## 4. Full offline replay and figure rebuild

```sh
python3.10 -m venv .replay
python3.10 -m venv .transfer
.replay/bin/python -m pip install -r paper/v20_preprint/requirements-replay.txt
.transfer/bin/python -m pip install -r paper/v20_preprint/requirements-transfer.txt
.replay/bin/python scripts/verify_artifact.py --full \
  --quick-python .quick/bin/python --transfer-python .transfer/bin/python --workers 8
```

Three locked Python 3.10.12 environments separate upstream dependency constraints: `.quick` isolates minimal `pycsep==0.6.3` smoke replay (`scipy==1.13.0`, `matplotlib==3.7.1`, `pandas==2.2.1`), `.replay` provides the full audit and figure-generation stack (`scipy==1.15.1`, `matplotlib==3.10.0`, `scikit-learn==1.6.1`, `geopandas==0.14.4`, `fiona==1.10.1`), and `.transfer` pins `pyod==2.0.5` with `numba==0.61.2`. `greenlet` is an optional asynchronous SQLAlchemy dependency present in `.replay` and absent from `.quick`; synchronous offline replay does not use it. Add `--strict-lockfile` to enforce every pinned package. To rebuild all **9/9** publication figures offline at native NeurIPS widths (with verified $\ge 6.5$\,pt text and zero label overlaps):

```sh
.replay/bin/python scripts/build_v20_figures.py --output-dir /tmp/audit_figs
```

To recompile the signed V20 preprint PDF from `paper/v20_preprint/`:

```sh
tectonic -X compile --outdir . manuscript.tex
```

## 5. Evidence coverage and licensing

| Paper evidence | Offline replay input |
| --- | --- |
| Public abstention-consistent API | `finiterank.spatial_rank` / `src/spatial_rank.py` (`loo_scores`, `loo_brier_scores`, `stratified_rank`, `split_rank`, exact rational three-valued rules) and unit tests |
| Synthetic $2K=512$ Brier vs.\ log & count-shift check | Recomputed offline in `--full` (pooled & exact-count Brier/log, size-stratified Uniform $\lambda=2$ null, and Uniform $\lambda=2\to 4$ count-shift control) |
| Benchmark 10k two-tail flips, 6$\times$6 flip matrix & $\tau$/Brier sensitivity | Frozen 980 nonempty CA ETAS records (`rows.jsonl`) and frozen scoring-sensitivity receipt (including 98 regular vs.\ 7 Ridgecrest days split) |
| California threshold, abstention & cluster-$t_{12}$ audit | 28,000 frozen score rows, three-way abstention breakdown, 30,000 paired year draws (14-year & balanced 13-year) |
| Chronological Italy & uniform-$\tau$ baselines | 364 raw daily prediction banks, 168-day primary CI receipt, 196-day quadtree holdout receipt, three-way abstention breakdown, and 8-arm post hoc uniform-$\tau$ / Brier baselines |
| Paired ETAS and SMASH | Derived evaluation summaries, 15-contrast table with omit-one-day ranges, and 10-day day-2793 bounds (raw SMASH `catalogs.csv` and upstream weights omitted) |
| Shuttle and Landsat (7 PyOD detectors + 30-split ECOD) | Verbatim UCI archives, full 30-split Landsat 36D cohort means $\pm$ SD (including all ECOD modes), Shuttle official split, and single-point ECOD diagnostics |
| Five-year inlabru archive | Bayesian ensemble roster and replay receipt for all 18 cells (original data linked by DOI) |

Original code is licensed under **MIT**; the signed preprint, protocols, configs, and derived evaluation tables are licensed under **CC BY 4.0** (see `LICENSE` and repository root `LICENSE-paper`). Third-party datasets retain their original licenses (UCI CC BY 4.0, INGV ISIDe CC BY 4.0, USGS ComCat Public Domain, Bayliss Zenodo Other-Open). SMASH upstream code, model checkpoints, and SMASH-sampled raw catalog CSVs have no explicit upstream license and are not redistributed.
