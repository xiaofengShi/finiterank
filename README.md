# FiniteRank

Calibrated finite-sample rank tests for simulation banks and conformal anomaly cutoffs.

**English** · [简体中文](README.zh.md)

[![Code license: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Paper license: CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey)](LICENSE-paper)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![Pure-stdlib core](https://img.shields.io/badge/core-pure%20stdlib-teal)](src/finiterank/spatial_rank.py)
[![Zenodo concept DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23943524-blue)](https://doi.org/10.5281/zenodo.23943524)

**[Homepage](https://xiaofengshi.github.io/finiterank/)** ·
**[Paper (PDF)](paper/preprint/manuscript.pdf)** ·
**[Video Summary](#video-summary)** ·
**[Examples](examples/README.md)** ·
**[Reproduction Guide](docs/reproducing.md)** ·
**[简体中文](README.zh.md)**

*How Reference Reuse and Event Removal Shape Earthquake Forecast Evaluation.* Xiaofeng Shi, Qian Kou, and Hua Zhou, Beijing Academy of Artificial Intelligence.

## Video summary

[![Silent preview of the FiniteRank video summary; click to open the full video with sound](paper/video/teaser_en.gif)](paper/video/finiterank_summary.mp4)

A silent preview of the 3.6-minute 1080p walkthrough. Open the full video with sound:
**[English MP4](paper/video/finiterank_summary.mp4)** ·
**[中文 MP4](paper/video/finiterank_summary_zh.mp4)** ·
[English SRT](paper/video/finiterank_summary.srt) ·
[narration script](paper/video/narration_script.md) ·
[all video files](paper/video/)

## Quick start

Python 3.10+. Exact-rational rank intervals and three-valued verdicts in `finiterank.spatial_rank` depend solely on the Python standard library; array scoring lazily imports NumPy and accepts dense arrays or SciPy sparse matrices.

```bash
pip install -e .                  # zero-dependency pure-stdlib core
pip install -e ".[array]"         # adds NumPy & SciPy for LOO/split scoring
pip install -e ".[test]"          # adds pytest
python -m pytest -q
```

Verify zero third-party imports for the exact-rational core:

```bash
PYTHONPATH=src python3 -S -c "import sys, finiterank, finiterank.spatial_rank; assert 'numpy' not in sys.modules; print('STDLIB_OK')"
```

Minimal catalog evaluation and conformal anomaly-cutoff calibration:

```python
import numpy as np
import finiterank as fr

# Stack simulated reference catalogs (rows 0..2K-1) and observed catalog (last row)
catalogs = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=int)

# 1) Permutation-equivariant O(nnz) leave-one-out scores: smoothed log (tau=1) or bounded Brier (tau=0)
log_scores, sizes = fr.loo_scores(catalogs, tau=1.0)
brier_scores, _ = fr.loo_brier_scores(catalogs)

# 2) Stratified randomized rank:
#    m_min=None (pooled), m_min=1 (exact-count), m_min=100 (Mondrian bins),
#    hybrid_exact_max=2 & m_min=100 (exact for n<=2, Mondrian-binned for n>=3)
rank = fr.stratified_rank(log_scores, sizes, uniform=0.37, m_min=1)

# 3) Exact-rational three-valued verdict & abstention cause (stdlib fractions.Fraction)
verdict = fr.classify_three_valued(rank, cutoff=0.025, two_sided=True, inclusive=True)
cause = fr.classify_abstention_cause(rank, cutoff=0.025, two_sided=True, inclusive=True)
# -> verdict='abstain', cause='underpowered_stratum' (min_stratum_for_rejection(0.025, two_sided=True) == 39)

# 4) Finite-sample conformal cutoff calibration for inductive anomaly detectors
#    (for transductive detectors such as ECOD, score calibration & test points individually)
cal_out = fr.split_rank(cal_scores=[0.1, 0.4, 0.9], test_scores=[1.2, 0.2], alpha=0.05)
```

For pyCSEP `CatalogForecast` objects, convert each catalog to its gridded spatial count row (`c.spatial_counts()`) and stack simulated references above the observed catalog (`np.vstack([ref_rows, obs_row])` or `scipy.sparse.vstack`). The paired two-bank helper `from finiterank import spatial_ensemble_audit` is also exported lazily when NumPy and SciPy are installed.

Run all three self-contained demos directly from a fresh clone (`examples/`):

```bash
python examples/spatial_rank_demo.py
python examples/budget_sweep_demo.py
python examples/anomaly_cutoff_demo.py
```

## Why FiniteRank

Finite-bank simulation and density tests can look calibrated in aggregate while failing mechanistically. Auditing pyCSEP's catalog spatial consistency test (S-test) alongside fixed-$\alpha$ continuous anomaly cutoffs (`PyOD 2.0.5`) isolates four mechanisms:

1. **In-sample reference reuse:** simulated references are scored against an empirical density fitted on themselves, inflating reference scores relative to an independent observation (`Proposition 1` and deterministic KL/$\chi^2$ shift bound).
2. **Silent event removal:** observed events landing in unsampled grid cells ($F_j = 0$) are silently deleted, removing $-\infty$ terms and pushing supported observed scores upward (`Eq. 1`).
3. **Unrandomized ties:** at sparse daily rates, catalogs collapse onto the singly visited floor score $\log(1/M)$, so inclusive vs. strict tie rules suppress or saturate rejections (`Proposition 2`).
4. **Transductive batch leakage (continuous cutoffs):** in fixed-$\alpha$ anomaly detection, KDE suffers self-kernel reuse collapse, while transductive `ECOD` (`yzhao062/pyod#426`) concatenates training and test batches, leaking test anomalies into empirical CDF cutoffs.

Under conditional independent placement and bounded concentration, **Theorem 1** proves a proportional limit ($J, 2K \to \infty$ at fixed mean pooled count $\bar\mu = 2K\lambda/J$) that unifies reuse, removal, and ties with no fitted constant, matching all 32 exact-tie null metrics in the same-panel benchmark within `1.1 pp`.

![Budget sweep showing native pyCSEP S-test rejection spanning 0-69% across simulation budgets while the calibrated reference stays on the 5% line](paper/preprint/figures/budget_sweep.png)

Treating the observation symmetrically alongside simulated references restores finite-sample calibration at every simulation budget without deleting observed events (`Propositions 3–4`). By **Proposition 5**, pooled LOO Brier exhibits a reverse zero-overlap size gradient (strictly decreasing in event count $n_d$), so pair it with exact-count stratification (`m_min=1`) whenever count misspecification is possible.

![Method overview comparing asymmetric native S-test with permutation-equivariant symmetric LOO scoring and exact-rational three-valued decision geometry](paper/preprint/figures/method_and_decision.png)

## Main paper results

Every metric below matches the accompanying paper ([`paper/preprint/manuscript.pdf`](paper/preprint/manuscript.pdf)):

| Benchmark / audit | Native / baseline behavior | Repaired / stratified outcome |
|---|---|---|
| **Synthetic 92k-panel calibration** (8 null cells, $2K \in \{512, 10{,}000\}$, 5% lower tail) | Valid-panel rejection spans `0.0%–68.8%` (`22.2%` at uniform $\lambda=20$, 10k catalogs; up to `74.0%` invalid at $\lambda=2$, 512) | Split (`4.75%–5.18%`) and Symmetric LOO (`4.72%–5.20%`) pass the 16-cell Bonferroni gate with zero invalid results |
| **Synthetic $2K=512$ Brier & pure count-shift control** (2,000 panels/cell, Uniform $\lambda=2\to 4$) | Pooled LOO Brier ($\tau=0$) hits `100.0%` on zero-overlap $\lambda=2$ nulls at $n_o \ge 5$ and triggers **`21.45%` rand. / `17.85%` 3-val.** false spatial rejection under pure count shift | Exact-count LOO eliminates the reverse size gradient: **`5.25%` rand. / `0.00%` 3-val.** under count shift (exact-count Brier & log coincide at `14.60% / 1.30%` on sparse hotspot shift) |
| **10k CA ETAS EarthquakeNPP** (105 days, `980` nonempty tests) | 5% lower tail: Native `42/969` (`4.3%`, `11` invalid); retaining unsupported events adds **`84`** rejections (`126/980` smoothed reuse), all in the `130`-test removal subset. Two-tail ($0.05\le p\le 0.95$): `874` Native passes | LOO log ($\tau=1$) yields `876` two-tail passes yet flips **`64` verdicts oppositely** (`+31 / -29`); across $\tau \in \{1, 100, J=7{,}682\}$ and LOO Brier, flips span **`30–64`** (`30` at $\tau=J$; `51` for Brier with `44` within-subset cancellations). All `64/30/57` log/split flips fall on the **`98` regular dates** (`0/70` on 7 Ridgecrest days). Same-grid $0.5^\circ$ real CA days: `0/90` one-sided, `1/90` two-tail |
| **Prespecified Italy holdouts** (196-day quadtree, `896` tests; 168-day $0.5^\circ$, `1,724` tests) | 196-day quadtree ($0.35^\circ$ two-tail): pooled LOO over-rejects $n_o=1$ nulls (`12.96%`) while missing active-day ($n_o \ge 3$) shifts (`0.33%`) | Exact-count minus pooled is **`-2.64 pp` (`95% CI [-7.54, +2.76]`)** matched (ruling out `+5.0 pp` margin; `+1.81 pp [-0.67, +4.40]` nominal), recovers active-day ($n_o \ge 3$) shift detection (**`11.99%`** vs. `0.33%`), and doubles 3-val. shift abstention (`27.90%` vs. `13.73%`; 90 real days: `82/0/8` native, `81/1/8` pooled, `74/0/16` exact). 168-day one-tail contrast: **`+3.13 pp` (`[-0.80, +9.84] pp`, inconclusive)** |
| **7-detector PyOD & 30-split Landsat 36D / Shuttle ECOD audit** (nominal 5%) | Severe self-kernel collapse isolates to KDE: Landsat (`bw=1.0`) **`+49.44 ± 3.67 pp`** (`54.69% -> 5.25%`); Shuttle (`bw=0.10`) **`88.28% -> 5.36%`** (GMM `+2.87 ± 2.23 pp`; OCSVM/IForest/LOF/KNN `+0.10–+0.72 pp`). Mixed-batch `ECOD` collapses to **`0.00% / 1.55%`** (native) and **`0.00% / 1.44%`** (`split_rank`) | Single-point inductive scoring restores `ECOD` false rejection to **`5.26% / 4.70%`** (native) and **`4.78% / 4.96%`** (`split_rank`) on Landsat / Shuttle and lifts anomaly detection from `11.82% / 28.32%` to **`51.60% / 62.52%`** |

On the external five-year California inlabru archive of Bayliss et al. (2022) (`18` model-window cells, 5% lower tail), pooled LOO changes `1/18` verdicts (`SRMSNK` 2011–2016: reject $\to$ pass), while exact-count yields 12 passes, 3 rejections, and 3 abstentions.

![10k California ETAS cancellation by removal subset and seven-detector PyOD / ECOD audit on Landsat 36D and Shuttle](paper/preprint/figures/benchmark_cancellation.png)

**Scope and caveats.** Exact calibration holds under exchangeability of a correct forecast. Pooled LOO Brier avoids the $\tau=1$ log-cliff but requires count fidelity or exact-count stratification under sparsity; exact-count LOO guarantees per-count calibration at the cost of higher three-valued abstention on sparse days. All findings evaluate statistical test procedures rather than endorsing or ranking any forecasting model.

## Repository layout

| Path | Contents |
|---|---|
| `src/finiterank/` | Public `finiterank` package (`spatial_rank.py` pure-stdlib core, `calibration.py`, `ensemble_audit.py`) |
| `examples/` | [Three fast self-contained runnable demos](examples/README.md) (`spatial_rank_demo.py`, `budget_sweep_demo.py`, `anomaly_cutoff_demo.py`) |
| `tests/` | Unit tests covering pure-stdlib isolation, exact-rational boundaries, LOO/Brier/Mondrian/hybrid ranks, `split_rank`, and calibration helpers |
| `data/attributed/` | Verbatim UCI Statlog Landsat & Shuttle archives plus third-party attribution notices (`ISIDE.md`, `LANDSAT.md`, `SHUTTLE.md`) |
| `paper/` | [Signed preprint (`paper/preprint/`), LaTeX sources, 9 figures, tables, and bilingual 1080p summary videos (`paper/video/`)](paper/README.md) |
| `docs/` | [Reproduction guide](docs/reproducing.md) covering local demos vs. full offline Zenodo evidence-bundle replay |
| `site/` | Bilingual GitHub Pages homepage source (`sh site/build.sh` builds `_site/`) |
| `.github/workflows/` | Automated tests + example smoke tests (`tests.yml`) and GitHub Pages deployment (`pages.yml`) |

## Citation

```bibtex
@misc{shi2026reuse,
  title={How Reference Reuse and Event Removal Shape Earthquake Forecast Evaluation},
  author={Shi, Xiaofeng and Kou, Qian and Zhou, Hua},
  year={2026},
  note={Preprint; FiniteRank code, protocols, and paper at https://github.com/xiaofengShi/finiterank}
}
```

## License

Code (`src/`, `examples/`, `tests/`): MIT License (`LICENSE`). Paper, figures, and tables (`paper/`): CC BY 4.0 (`LICENSE-paper`). Third-party dataset credits, upstream licenses, and the explicit SMASH non-redistribution notice are in [`NOTICE`](NOTICE).
