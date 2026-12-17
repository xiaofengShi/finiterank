# Reproducing Results and Using FiniteRank

Companion reproduction guide for *Auditing Rank-Based Evaluation with Finite Reference Banks* ([arXiv:2612.21959](https://arxiv.org/abs/2612.21959) · [Hugging Face Papers](https://huggingface.co/papers/2612.21959) · [PDF](https://arxiv.org/pdf/2612.21959); 47-page signed preprint with 8 archived secondary tables in [`EXTENDED_AUDITS.md`](../paper/preprint/EXTENDED_AUDITS.md)).

This guide covers:
1. Standalone installation and zero-dependency core verification of `finiterank` (`v0.3.0`).
2. Running the self-contained examples and unit tests directly from a fresh clone of this repository.
3. Unified offline receipt & trial-array verification (`verify_submission.py`) and full regeneration from source (CPU/GPU) via the companion evidence archive.

## 1. Standalone installation (pure-stdlib core)

`finiterank` requires Python 3.10+. Exact-rational rank intervals, three-valued decision rules, and Proposition 6 contiguous feasibility binning in `finiterank.spatial_rank` depend **solely on the Python standard library** (`fractions.Fraction`); numerical array scoring lazily imports NumPy and accepts dense 2D arrays or SciPy sparse matrices/arrays.

```bash
# Pure-stdlib core (zero mandatory third-party dependencies)
pip install -e .
PYTHONPATH=src python3 -S -c "import sys, finiterank, finiterank.spatial_rank; assert 'numpy' not in sys.modules and 'scipy' not in sys.modules; print('STDLIB_OK')"

# Array scoring and tests (77 core tests + 3 optional native pyCSEP tests)
pip install -e ".[test]"
python -m pytest -q
```

Optional extras in `pyproject.toml`:
- `.[array]` — `numpy`, `scipy` for LOO log/Brier scoring, singleton diagnostics, stratified ranking, pointwise ECOD/COPOD scoring, and `spatial_ensemble_audit`.
- `.[native]` — adds `pycsep==0.6.3` for native S-test parity checks (not required by FiniteRank repairs).
- `.[transfer]` — adds `scikit-learn` and `pyod` (`2.0.5` / `3.6.9`) for multi-detector PyOD parity checks.

## 2. Running examples directly from this repository

All three scripts in [`examples/`](../examples/README.md) run directly on a fresh clone using only `numpy` and `scipy` (no external downloads, `pyCSEP`, or `PyOD` needed):

```bash
python examples/spatial_rank_demo.py    # Core API, Theorem 2 diagnostics, Prop. 6 feasibility bins, [0, 1/40] boundary & count-shift control
python examples/budget_sweep_demo.py    # Reference reuse + removal + ties vs. FiniteRank split & LOO repairs
python examples/anomaly_cutoff_demo.py  # Bundled UCI Statlog Landsat 36D: KDE reuse & transductive ECOD vs. pointwise ECOD/COPOD + split_rank
```

## 3. Unified offline verification and full replay (companion evidence archive)

To keep the GitHub repository lightweight and focused on reusable code, the large frozen simulation banks, 364 raw Italian daily catalog ensembles, 28,000 California score rows, compressed STPP simulated cell lists, per-trial neural SBI `.npz` archives (`sbi_multiseed_trials.npz`, `sbi_multiarch_trials.npz`), and full replay scripts are distributed as a self-contained offline evidence bundle (Zenodo concept DOI: [10.5281/zenodo.23943524](https://doi.org/10.5281/zenodo.23943524); see full command reference in [`paper/preprint/REPRODUCE.md`](../paper/preprint/REPRODUCE.md)).

Inside the extracted companion verification archive:

1. **Unified offline verifier (`< 10 s`, Python 3 + NumPy or stdlib-only)**:
   ```bash
   python3 scripts/verify_submission.py                  # full stdlib + NumPy recomputation from .npz & JSON receipts
   python3 -S scripts/verify_submission.py --stdlib-only # zero-third-party rational/integer tests + SHA-256 digests
   ```
   Independently verifies standalone `spatial_rank` exact-arithmetic tests, every bundled receipt SHA-256 digest in `artifact-index.json` (archived verbatim in `paper/preprint/EXTENDED_AUDITS.md`), and from-scratch recomputation of 5-seed MDN & RQ-NSF SBI metrics (160 models / 840,000 paired evals, discrete-null $\chi^2_{27}$ SBC, exact float32 tie counts) and PyOD 3.6.9 6-context flip counts directly from archived `.npz` arrays and split records.

2. **Ten-day raw-catalog pyCSEP smoke check & historical index check** (lockfiles in `paper/preprint/requirements-{quick,replay,transfer,test}.txt`):
   ```bash
   python3 scripts/verify_artifact.py --index-only
   python3 scripts/verify_artifact.py --quick
   ```
   Executes `pyCSEP 0.6.3` across 24,096 saved California ETAS catalogs (10 days, 2 budgets, 3 grids) and verifies core audit receipts.

3. **Full CPU/GPU regeneration from source**:
   - Exact commands, seed schedules, hardware telemetry, and archived audit entry points for the conditional-allocation STPP offline replay (15,960 checks), post-hoc selection and masked ETAS power audits, PyOD 3.6.9 150-fit 6-context controls, and 5-seed multi-architecture neural SBI (80 MDNs + 80 RQ-NSFs, 2× A100 GPUs) are documented in [`paper/preprint/REPRODUCE.md`](../paper/preprint/REPRODUCE.md).
   - All **11/11** publication figures rebuild cleanly from the companion evidence archive receipts (`scripts/build_figures.py --verify-figure-hashes`).

## 4. Evidence coverage and licensing

- **Original code** (`src/`, `examples/`, `tests/`): MIT License (`LICENSE`).
- **Paper, figures, and tables** (`paper/`): CC BY 4.0 (`LICENSE-paper`).
- **Third-party data & non-redistribution**: UCI Statlog Landsat and Shuttle (`data/attributed/`) and INGV ISIDe carry CC BY 4.0; USGS ComCat is U.S. Public Domain; Bayliss et al. (2022) is linked by DOI (`10.5281/zenodo.6534724`). Unlicensed SMASH upstream code, model checkpoints, and raw SMASH catalog CSVs are never redistributed. Full credits are in [`NOTICE`](../NOTICE).
