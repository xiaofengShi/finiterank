# Reproducing Results and Using FiniteRank

This guide covers:
1. Standalone installation and zero-dependency core verification of `finiterank`.
2. Running the self-contained examples and unit tests directly from a fresh clone of this repository.
3. Full offline replay of all frozen benchmark banks, audit tables, and all 9/9 publication figures from the companion evidence archive.

## 1. Standalone installation (pure-stdlib core)

`finiterank` requires Python 3.10+. All exact-rational rank interval and three-valued decision rules in `finiterank.spatial_rank` depend **solely on the Python standard library** (`fractions.Fraction`); numerical array scoring lazily imports NumPy and accepts either dense 2D arrays or SciPy sparse matrices.

```bash
# Pure-stdlib core (zero mandatory third-party dependencies)
pip install -e .
PYTHONPATH=src python3 -S -c "import sys, finiterank, finiterank.spatial_rank; assert 'numpy' not in sys.modules; print('STDLIB_OK')"

# Array scoring and tests
pip install -e ".[test]"
python -m pytest -q
```

Optional extras in `pyproject.toml`:
- `.[array]` — `numpy`, `scipy` for LOO log/Brier scoring, stratified ranking, and `spatial_ensemble_audit`.
- `.[native]` — adds `pycsep==0.6.3` for native S-test parity checks (not required by FiniteRank repairs).
- `.[transfer]` — adds `scikit-learn` and `pyod==2.0.5` for full seven-detector PyOD parity checks.

## 2. Running examples directly from this repository

All three scripts in [`examples/`](../examples/README.md) run directly on a fresh clone using only `numpy` and `scipy` (no external downloads or `pyCSEP` needed):

```bash
python examples/spatial_rank_demo.py    # Core API, exact-rational [0, 1/40] boundary, and pure count-shift control
python examples/budget_sweep_demo.py    # Reference reuse + removal + ties vs. FiniteRank split & LOO repairs
python examples/anomaly_cutoff_demo.py  # Bundled UCI Statlog Landsat 36D: KDE reuse & transductive ECOD vs. split_rank
```

## 3. Full offline paper replay (companion evidence archive)

To keep the GitHub repository lightweight and focused on reusable code, the large frozen simulation banks, 364 raw Italian daily catalog ensembles, 28,000 California score rows, full replay scripts, and frozen experiment manifests are distributed as a self-contained offline evidence bundle (Zenodo concept DOI: [10.5281/zenodo.23943524](https://doi.org/10.5281/zenodo.23943524); see also `paper/preprint/REPRODUCE.md`).

Inside the extracted evidence archive, the complete verification pipeline runs offline with zero network access:

1. **Standard-library integrity & integer-rule check** (`python3 -S`, zero third-party packages):
   ```bash
   python3 -S scripts/verify_artifact.py --index-only
   ```
   Verifies every SHA-256 digest in `artifact-index.json`, the Bayliss et al. (2022) archival receipt (18 cells / 72 records), and exact-integer `spatial_rank` parity across all 5,820 Italian archive records (including Italy day 5019 at `[0, 1/40]`).

2. **Ten-day raw-catalog pyCSEP smoke check** (`.quick` venv from `paper/preprint/requirements-quick.txt` + `requirements-test.txt`):
   ```bash
   .quick/bin/python scripts/verify_artifact.py --quick-python .quick/bin/python
   ```
   Executes `pyCSEP 0.6.3` across 24,096 saved California ETAS catalogs (10 days, 2 budgets, 3 grids) and verifies core audit receipts and active LaTeX tables.

3. **Full offline replay & 9/9 figure rebuild** (three isolated Python 3.10 venvs separating `pycsep==0.6.3`, full `scipy`/`matplotlib`/`geopandas` replay, and `pyod==2.0.5`; lockfiles live in `paper/preprint/requirements-{quick,replay,transfer,test}.txt`):
   ```bash
   .replay/bin/python scripts/verify_artifact.py --full \
     --quick-python .quick/bin/python --transfer-python .transfer/bin/python --workers 8
   ```
   Rebuilds the chronological Italian holdouts (168-day and 196-day quadtree) from 364 raw catalog banks, the synthetic `2K=512` Brier/log and count-shift controls, the California 13-year cluster-$t_{12}$ and abstention audits from 28,000 score rows, the 30-split seven-detector and single-point ECOD PyOD tables from the verbatim UCI archives, all 10k California ETAS $\tau$/Brier flip receipts, and all **9/9** native-scale publication figures.

## 4. Evidence coverage and licensing

- **Original code** (`src/`, `examples/`, `tests/`): MIT License (`LICENSE`).
- **Paper, figures, and tables** (`paper/`): CC BY 4.0 (`LICENSE-paper`).
- **Third-party data & non-redistribution**: UCI Statlog Landsat and Shuttle (`data/attributed/`) and INGV ISIDe carry CC BY 4.0; USGS ComCat is U.S. Public Domain; Bayliss et al. (2022) is linked by DOI (`10.5281/zenodo.6534724`). Unlicensed SMASH upstream code, model checkpoints, and raw SMASH catalog CSVs are never redistributed. Full credits are in [`NOTICE`](../NOTICE).
