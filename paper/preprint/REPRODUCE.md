# Reproducibility & Verification Guide

This archive supports two distinct, explicitly separated workflows:
1. **Archive-native offline verification (`< 10 s`, zero external dependencies beyond Python 3 + NumPy)**: verifies standalone `spatial_rank` exact-arithmetic tests, bundled SHA-256 receipts, and independent from-scratch recomputation of SBI and PyOD 3.6.9 statistics directly from archived per-trial `.npz` arrays and split records inside an extracted verification archive.
2. **Full regeneration from source (CPU/GPU)**: retrains neural models, replays raw earthquake catalogs with pyCSEP, and regenerates all 6 active manuscript figures (4 main + 2 appendix; 5 archived duplicate figures in `EXTENDED_AUDITS.md`).

---

## 1. Quick Offline Verification (Works Inside Extracted Verification Archive)

From the extracted archive root (or repository root):

```bash
# Full stdlib + NumPy verification (< 10 seconds):
python3 scripts/verify_submission.py

# Zero-third-party stdlib-only mode (rational/integer spatial_rank tests + SHA-256 receipts + hygiene):
python3 -S scripts/verify_submission.py --stdlib-only
```

What `verify_submission.py` independently checks:
1. **Standalone `src/spatial_rank.py` exactness tiers**: exact rational (`fractions.Fraction`) and integer-count rank decisions (`p_exact`, `exact_ratio_loo_scores`, three-valued rules, tie invariance, exact-complement checks, and contiguous Proposition 6 stratification).
2. **SHA-256 receipt integrity**: verifies the delivered digests of bundled JSON and `.npz` audit records directly against `artifact-index.json` (human-readable digest ledger archived in `EXTENDED_AUDITS.md`) (archive-native paths without pre-anonymization build artifacts).
3. **Independent from-scratch trial recomputation**: loads per-trial binary/rank `.npz` archives (`sbi_multiseed_trials.npz`, `sbi_multiarch_trials.npz`) and 150-fit split records (`pyod_369_controls_v33.json`) to recompute pooled LOO KDE rates, 5-seed Student-$t_4$ means, discrete-null stratified $\chi^2_{27}$ Talts SBC statistics, exact float32 tie counts (25/420k MDN, 19/420k RQ-NSF), and PyOD 3.6.9 composition / exact $2\times$-duplication / pointwise flip counts directly from raw arrays.
4. **Submission hygiene**: verifies zero `PROVENANCE.md` or identity leaks in the extracted archive.

---

## 2. Unit Tests, Raw-Catalog pyCSEP Smoke Check, and Full CPU Replay

In the pinned source repository (`requirements-test.txt` / `requirements-replay.txt`):

```bash
# Full unit test suite (745 tests; includes spatial_rank exact-arithmetic & parity tests):
.venv/bin/python -m pytest -q

# Standalone spatial_rank exactness tests only:
.venv/bin/python -m pytest -q tests/test_v27_spatial_rank.py

# 10-day raw-catalog California ETAS pyCSEP 0.6.3 smoke check (24,096 raw catalogs):
python3 scripts/verify_artifact.py --quick

# Full CPU replay (synthetic support & stratification panels, analytic SBI, classical PyOD):
python3 scripts/verify_artifact.py --full

# Frozen index verification of all historical receipts:
python3 scripts/verify_artifact.py --index-only

# Conditional-allocation STPP offline replay (all 15,960 certified STPP checks, ~4 CPU workers):
python3 scripts/audit_v29_conditional.py --workers 4
```


### Standalone Installation & Minimal `spatial_rank` API Usage

```bash
python3 -m pip install --no-deps --no-build-isolation .
```

```python
import numpy as np
import spatial_rank as sr

ref_catalogs = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 0]], dtype=int)
obs_row = np.array([[0, 0, 2]], dtype=int)

# 1) Pre-deployment clustered missing-mass diagnostic (Theorem 2: reference bank ONLY)
diag = sr.catalog_singleton_diagnostics(ref_catalogs)

# 2) Permutation-equivariant LOO scoring (exact-ratio log + integer-numerator Brier)
catalogs = np.vstack([ref_catalogs, obs_row])
log_scores, sizes = sr.loo_scores(catalogs, tau=1.0)
brier_exact, _ = sr.loo_brier_scores(catalogs, return_exact=True)

# 3) Contiguous Proposition 6 stratification & exact rational three-valued verdict
bins = sr.feasibility_hybrid_bins(sizes, cutoff=0.025, two_sided=True)
rank = sr.stratified_rank(log_scores, sizes, uniform=0.37, feasibility_cutoff=0.025, two_sided=True)
verdict = sr.classify_three_valued(rank, cutoff=0.025, two_sided=True)

# 4) Pointwise PyOD split_rank calibration (self-contained toy arrays)
rng = np.random.default_rng(0)
X_train = rng.normal(size=(64, 3))
X_cal = rng.normal(size=(32, 3))
X_query = rng.normal(loc=3.0, size=(4, 3))
cal_s = sr.ecod_single_point_scores(X_train, X_cal)
qry_s = sr.ecod_single_point_scores(X_train, X_query)
res = sr.split_rank(cal_s, qry_s, alpha=0.05, uniform=0.37)
```

### `src/spatial_rank.py` Exactness Tiers
- **Exact rational / integer**: rank intervals, three-valued verdicts, exact-count/contiguous Proposition 6 bin construction, exact integer-ratio $\tau=1$ / $\tau=J$ LOO ordering, and rational Brier option.
- **Floating-point**: general multi-cell log scores and floating-point KDE/neural scorer evaluations (all exact-tie counts explicitly audited and bounded).

---

## 3. Full Regeneration of Multi-Architecture SBI, PyOD 3.6.9, and Dual-Grid STPP

### 3a. PyOD 3.6.9 150-Fit Equal-Batch & Exact $2\times$-Duplication Audit (CPU, ~3 min on 25 workers)

```bash
WHEELS="${WHEEL_DIR:?set WHEEL_DIR to SHA-256-pinned PyOD 3.6.9 wheel dir}"
OUT="$(mktemp -d "$(pwd -P)/results/runs/pyod369-replay-XXXXXX")"
.venv/bin/python scripts/audit_v33_pyod_controls.py "$OUT/pyod_369_controls_v33.json" \
  --wheel-dir "$WHEELS" --workers 25
```
- Verified receipt (`results/runs/manuscript_audits_v33_20261213/pyod_369_controls_v33.json`):
  `sha256=9e548e8f50ee5095fd50c7a514bd233a63f4edc6e9895a1053303e95fb3533cc`
  (`175.95 s` wall, `3,704.45 s` summed worker CPU, `82.28 MiB` parent / `839.65 MiB` max worker RSS on AMD EPYC 7742).

### 3b. Five-Seed 80-MDN Decoupled SBI Base (2x A100-SXM4-40GB, ~26 min makespan)

```bash
OUT="$(mktemp -d "$(pwd -P)/results/runs/sbi-mdn-replay-XXXXXX")"
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python scripts/audit_v32_sbi_multiseed.py shard \
  --tasks two_moons,gaussian_linear_10d --seeds 0,1,2,3,4 \
  --shard-json "$OUT/s0.json" --shard-npz "$OUT/s0.npz"
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python scripts/audit_v32_sbi_multiseed.py shard \
  --tasks slcp,bernoulli_glm_10d --seeds 0,1,2,3,4 \
  --shard-json "$OUT/s1.json" --shard-npz "$OUT/s1.npz"
.venv/bin/python scripts/audit_v32_sbi_multiseed.py merge \
  --shard-jsons "$OUT/s0.json" "$OUT/s1.json" --shard-npzs "$OUT/s0.npz" "$OUT/s1.npz" \
  --output "$OUT/sbi_multiseed.json" --npz-output "$OUT/sbi_multiseed_trials.npz"
```
- Verified receipts:
  - `sbi_multiseed.json`: `sha256=f3fbbeefc68c78cb5685789380031dfa7285cf4ce2a92ba2a5dc693487bf34c3`
  - `sbi_multiseed_trials.npz`: `sha256=cee4b42cd6d3ab0c6e7b5780f3d3e48979267c4c8317f802a4c549a572c171c1` (`629,737` B; `1,558.3 s` makespan, `1,662.3 MiB` max shard RSS, `187.8/234.0 MiB` peak alloc/res VRAM/GPU).

### 3c. Five-Seed 80-RQ-NSF + 5-Seed Matched Neural Nulls + Dispersion Audit (2x A100-SXM4-40GB, ~44 min makespan)

```bash
OUT="$(mktemp -d "$(pwd -P)/results/runs/sbi-multiarch-replay-XXXXXX")"
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python scripts/audit_v33_sbi_multiarch.py shard \
  --tasks two_moons,gaussian_linear_10d --seeds 0,1,2,3,4 \
  --shard-json "$OUT/s0.json" --shard-npz "$OUT/s0.npz"
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python scripts/audit_v33_sbi_multiarch.py shard \
  --tasks slcp,bernoulli_glm_10d --seeds 0,1,2,3,4 \
  --shard-json "$OUT/s1.json" --shard-npz "$OUT/s1.npz"
.venv/bin/python scripts/audit_v33_sbi_multiarch.py merge \
  --shard-jsons "$OUT/s0.json" "$OUT/s1.json" --shard-npzs "$OUT/s0.npz" "$OUT/s1.npz" \
  --output "$OUT/sbi_multiarch.json" --npz-output "$OUT/sbi_multiarch_trials.npz"
```
- Verified receipts:
  - `sbi_multiarch.json`: `sha256=1720da43c465af2feff1b5e0fadb8e845bd3fcf614b76f189279828f0ca2fad4`
  - `sbi_multiarch_trials.npz`: `sha256=30090a8bc83c562221ed5e9dd387d9e5b1dd9d2c112a396f6120c018c4670665` (`979,503` B; `2,635.95 s` makespan, `1,679.7 MiB` max shard RSS, `187.07/280.0 MiB` peak alloc/res VRAM/GPU).

### 3d. Open MIT Dual-Grid Chronological Neural STPP & Normalized-Refit Replay (1x A100 GPU)

```bash
# Dual-grid (0.5 deg + 0.1 deg) training/simulation with isolated pyCSEP parity check:
.venv/bin/python scripts/audit_v25_stpp_fine_grid.py --output-dir "$OUT/stpp"
.venv/bin/python scripts/audit_v27_stpp_parity_zeropad.py --output-dir "$OUT/stpp_parity"

# Archived vs. normalized offspring-density refit panels & conditional-allocation replay:
DEST="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   .venv/bin/python scripts/generate_v29_panels.py archived "$DEST"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   .venv/bin/python scripts/generate_v29_panels.py normalized "$DEST"
cp results/runs/manuscript_audits_v29_20261212/smash.json "$DEST/"
.venv/bin/python scripts/audit_v29_conditional.py --source "$DEST" --workers 4
```

---


### 3e. Post Hoc Exact-Count STPP Selection & Matched-Size Masked ETAS Power Audit (CPU, ~16 s)

```bash
.venv/bin/python scripts/audit_v33_selection_power.py
```
- Inputs: `results/runs/manuscript_audits_v29_20261212/{conditional.json,archived.json.xz,normalized.json.xz}` and `results/runs/conditional_independent_audit_20261127_v1/rows_a.jsonl`.
- Verified receipt (`results/runs/manuscript_audits_v33_20261213/selection_power_v33.json`):
  `sha256=c4c7cbd15fe0743c8847ce4badc89ce9ccb16a9e1f95f836abf334016996e972` (verified inside extracted anonymous archive by `scripts/verify_submission.py`).

## 4. Rebuild Manuscript Figures & Compile Manuscript PDF

```bash
# Rebuild all 6 active manuscript figures (plus 5 archived duplicate figures) and verify Matplotlib 3.10.0 byte hashes:
python3 scripts/build_figures.py --verify-figure-hashes

# Rebuild Figure 4 directly from PyOD 3.6.9 & Multi-Architecture SBI receipts:
.venv/bin/python scripts/build_v33_figure4.py --out-dir /tmp/v33_figs

# Compile signed preprint manuscript PDF:
SOURCE_DATE_EPOCH=1797379200 tectonic manuscript.tex
```

## 5. Redistribution Scope & Third-Party Boundaries
- **Included (MIT code / CC BY 4.0 protocols & outputs)**: `src/spatial_rank.py`, verification & audit scripts, open MIT chronological Neural STPP code, 10-day California ETAS raw-catalog sample, 364 chronological Italian ETAS raw banks, and checksummed audit receipts / `.npz` trial arrays.
- **Excluded (license/size boundaries)**: Unlicensed third-party SMASH upstream code, weights, and raw SMASH-sampled catalog CSVs (only derived evaluation summaries redistributed); external Bayliss et al. `inlabru` archive (linked via DOI and SHA-256); bulk historical 10k ETAS raw simulation archives (represented by frozen scored records and receipts).
