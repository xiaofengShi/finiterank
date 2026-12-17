# FiniteRank

Auditing rank-based evaluation with finite reference banks: calibrated finite-sample rank tests, exchangeable support diagnostics, and pointwise conformal anomaly cutoffs.

**English** · [简体中文](README.zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.21959-b31b1b)](https://arxiv.org/abs/2612.21959)
[![Hugging Face Papers](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-ffd21e)](https://huggingface.co/papers/2612.21959)
[![Deep Reading (ZH)](https://img.shields.io/badge/Deep%20Reading-%E4%B8%AD%E6%96%87%E6%B7%B1%E8%AF%BB%E5%9B%BE%E8%B0%B1-2563eb)](https://xiaofengshi.github.io/paper-reading-skill/finiterank-deep-read.html)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Paper license: CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey)](LICENSE-paper)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![Pure-stdlib core](https://img.shields.io/badge/core-pure%20stdlib-teal)](src/finiterank/spatial_rank.py)
[![Zenodo concept DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23943524-blue)](https://doi.org/10.5281/zenodo.23943524)

**[arXiv:2612.21959](https://arxiv.org/abs/2612.21959)** ·
**[Hugging Face](https://huggingface.co/papers/2612.21959)** ·
**[Paper (PDF)](https://arxiv.org/pdf/2612.21959)** ·
**[Homepage](https://xiaofengshi.github.io/finiterank/)** ·
**[Deep Reading (ZH)](https://xiaofengshi.github.io/paper-reading-skill/finiterank-deep-read.html)** ·
**[Video Summary (6.1 min)](#video-summary)** ·
**[Examples](examples/README.md)** ·
**[Reproduction Guide](docs/reproducing.md)** ·
**[简体中文](README.zh.md)**

*Auditing Rank-Based Evaluation with Finite Reference Banks.* Xiaofeng Shi, Qian Kou, and Hua Zhou, Beijing Academy of Artificial Intelligence (BAAI). [arXiv:2612.21959](https://arxiv.org/abs/2612.21959) (`cs.LG`, Dec 2026) · [PDF](https://arxiv.org/pdf/2612.21959).

> **Naming note:** The zero-dependency `spatial_rank` core module referenced in the paper is packaged here as `finiterank.spatial_rank` and re-exported at the top level (`import finiterank as fr`).

## Video summary

[![Silent preview of the FiniteRank v0.3.0 video summary; click to open the full video with sound](paper/video/teaser_en.gif)](paper/video/finiterank_summary.mp4)

A silent preview of the 6.1-minute 1080p walkthrough covering the full manuscript (rank-symmetry Modes I–IIIb, Theorem 1–2, Proposition 6, 10k CA ETAS, fine-grid neural STPP, masked ETAS power, PyOD 3.6.9 exact $2\times$ duplication, and 160-model MDN/RQ-NSF neural SBI; narrated via `qwen-audio-3.0-tts-plus`, voice `longanzhi`). Open the full video with sound:

**[English MP4](paper/video/finiterank_summary.mp4)** ·
**[中文 MP4](paper/video/finiterank_summary_zh.mp4)** ·
[English SRT](paper/video/finiterank_summary.srt) ·
[narration script](paper/video/narration_script.md) ·
[all video files](paper/video/)

## Quick start

Python 3.10+. Exact-rational rank intervals, three-valued verdicts, and Proposition 6 feasibility binning in `finiterank.spatial_rank` depend solely on the Python standard library; numerical scoring lazily imports NumPy and accepts dense arrays or SciPy sparse matrices/arrays.

```bash
pip install -e .                  # zero-dependency pure-stdlib core
pip install -e ".[array]"         # adds NumPy & SciPy for LOO/split/pointwise scoring
pip install -e ".[test]"          # adds pytest
python -m pytest -q
```

Verify zero third-party imports for the exact-rational core:

```bash
PYTHONPATH=src python3 -S -c "import sys, finiterank, finiterank.spatial_rank; assert 'numpy' not in sys.modules and 'scipy' not in sys.modules; print('STDLIB_OK')"
```

Minimal catalog auditing, support diagnostics, and pointwise conformal anomaly calibration:

```python
import numpy as np
import finiterank as fr

# Stack simulated reference catalogs (rows 0..2K-1) and observed catalog (last row)
catalogs = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=int)

# 1) Permutation-equivariant O(nnz) leave-one-out scores: smoothed log (tau=1) or bounded Brier (tau=0)
log_scores, sizes = fr.loo_scores(catalogs, tau=1.0)
brier_scores, _ = fr.loo_brier_scores(catalogs)  # return_exact=True gives exact Fractions

# 2) Theorem 2 exchangeable support diagnostic directly from a reference bank
diag = fr.catalog_singleton_diagnostics(catalogs)

# 3) Stratified randomized rank & Proposition 6 contiguous feasibility bins:
#    m_min=None (pooled), m_min=1 (exact-count), m_min=100 (Mondrian bins),
#    feasibility_hybrid_bins(sizes, cutoff=0.05) (zero small-stratum abstention)
rank = fr.stratified_rank(log_scores, sizes, uniform=0.37, m_min=1)

# 4) Exact-rational three-valued verdict & abstention cause (stdlib fractions.Fraction)
verdict = fr.classify_three_valued(rank, cutoff=0.025, two_sided=True, inclusive=True)
cause = fr.classify_abstention_cause(rank, cutoff=0.025, two_sided=True, inclusive=True)
# -> verdict='abstain', cause='underpowered_stratum' (min_stratum_for_rejection(0.025, two_sided=True) == 39)

# 5) Query-batch-invariant pointwise ECOD/COPOD scoring + finite-sample conformal cutoffs
fit_x = np.random.default_rng(0).normal(size=(80, 4))
cal_x = np.random.default_rng(1).normal(size=(40, 4))
test_x = np.random.default_rng(2).normal(size=(10, 4))
cal_s = fr.ecod_single_point_scores(fit_x, cal_x)       # or fr.copod_single_point_scores
test_s = fr.ecod_single_point_scores(fit_x, test_x)
cal_out = fr.split_rank(cal_scores=cal_s, test_scores=test_s, alpha=0.05)
```

For pyCSEP `CatalogForecast` objects, convert each catalog to its gridded spatial count row (`c.spatial_counts()`) and stack simulated references above the observed catalog (`np.vstack([ref_rows, obs_row])` or `scipy.sparse.vstack`). The paired two-bank helper `from finiterank import spatial_ensemble_audit` is exported lazily when NumPy and SciPy are installed.

Run all three self-contained demos directly from a fresh clone (`examples/`):

```bash
python examples/spatial_rank_demo.py
python examples/budget_sweep_demo.py
python examples/anomaly_cutoff_demo.py
```

## Why FiniteRank

When spatial support is sparse—or when a reference bank both defines a score and supplies its comparison distribution—a rank test can look calibrated in aggregate while failing mechanistically. Across earthquake forecast testing (`pyCSEP`), anomaly detection (`PyOD 3.6.9` / `2.0.5`), and neural simulation-based inference (SBI), we unify these failures under one **rank-symmetry criterion** (*can the target trade places with a reference without changing how either is scored?*):

1. **Mode I — Fitting-role asymmetry (`O(1/M)`):** scoring references against an empirical density fitted on themselves inflates reference scores relative to an unseen target (`Proposition 1`, KL/$\chi^2$ shift bound, and KDE self-kernel collapse).
2. **Mode II — Support filtering & ties (proportional sparse limit):** silently deleting observed events outside reference support drops precisely the cases a calibrated alternative would reject (`Theorem 1` proportional limit within `1.1 pp` across all 32 exact-tie null endpoints; `Theorem 2` exchangeable catalog-singleton missing-mass and invalidity law; `Proposition 2` tie dominance).
3. **Mode IIIa — Query-batch coupling (`O(1)` persistent):** transductive batch scoring breaks calibration/query label-swap and peer-composition invariance (`DIF` query-batch standardization, `ECOD`/`COPOD` train+query empirical CDF concatenation).
4. **Mode IIIb — Input-standardization mismatch (`O(1)` persistent):** applying a mismatched standardization map to simulator draws vs. posterior draws dominates neural SBI rank calibration across model families and grows with reference budget.

## Key results

All rates below match [`paper/preprint/manuscript.pdf`](paper/preprint/manuscript.pdf) (47 pages: 9-page main text, References pp. 10–12, Appendices A–G pp. 13–47; 6 figures, 30 numbered tables across 28 table files, with 8 archived secondary tables in [`EXTENDED_AUDITS.md`](paper/preprint/EXTENDED_AUDITS.md)).

| Benchmark / audit | Native / baseline failure | Repaired / stratified outcome |
|---|---|---|
| **Synthetic 92k-panel nulls** (8 cells, `2K ∈ {512, 10k}`, 5% lower tail) | Native valid rejection spans `0.0%–68.8%` (`22.2%` at uniform $\lambda=20$, 10k; up to `74.0%` invalid; `Theorem 1` predicts all 32 endpoints within `1.1 pp`) | Independent split (`4.75%–5.18%`) and symmetric LOO (`4.72%–5.20%`) restore calibration with `0%` invalid across all cells |
| **10k CA ETAS EarthquakeNPP** (105 days, `980` nonempty tests) | Two-tail ($0.05\le p\le 0.95$): Native passes `874` (`11/980` invalid). 5% lower tail: `42/969`, while retaining unsupported events adds `84` rejections in the `130`-test removal subset | Symmetric LOO ($\tau=1$) passes `876` yet flips **`64` verdicts oppositely** among the `969` valid pairs (`30–64` flips across $\tau\in\{1,100,J\}$ and LOO Brier; all `64/30/57` log/split flips on 98 regular dates, `0/70` on 7 Ridgecrest days) |
| **Fine-grid Italian Neural STPP** (`3,988` eligible draws, $0.1^\circ$ vs. $0.5^\circ$ grid) | Refining the grid raises native invalidity from `1/3,988` to **`250/3,988`**; those 250 invalid draws account for **`207/216` (`95.5%` orig. / `94.8%` norm.)** pooled LOO rejections under the null | Exact-count LOO removes pooled singleton bias yet native invalidity still excises **`58.7% / 56.5%`** of expected rejections (`100%` at $n_o=1$, `69.8%/67.0%` at $n_o=2$). Bank-only certificate $(s-n)/(b+1)>\alpha$ flags pooled-LOO excision for $n\le 2$ on `25/25` dates |
| **Known-wrong ETAS & Italy quadtree holdout** (512 catalogs/day) | Post-hoc native validity masking of exact-count LOO (re-matched to `5.0%` null) erases **`-3.6` to `-65.6 pp`** power across `15/16` California/Italy misspecification cells. Prespecified 196d Italy quadtree exact minus pooled: **`-2.64 pp` `[-7.54, +2.76]`** (misses `+5.0 pp` target) | Contiguous feasibility-hybrid stratification (`Proposition 6`) eliminates small-stratum abstention (`0.00%`), restores Italy null `4.92%` (`14.10%` active-day shift), and yields post-hoc equal-realized-null curve `+2.86 [+0.47, +5.22] pp` at `5.0%` null |
| **PyOD 3.6.9 150-fit 6-context audit** (5 cohorts × 10 splits × 3 detectors, `4,450` normal / `4,350` anomaly anchors) | Equal-batch peer-composition swap flips **`17.40%` `DIF`**, **`3.98%` `ECOD`**, **`7.40%` `COPOD`** anomalies. Exact $2\times$ query duplication cleanly isolates mechanisms: **`DIF` `0/4,350` (`0.00%`)** vs. **`ECOD` `173/4,350` (`3.98%`)** and **`COPOD` `254/4,350` (`5.84%`)** from train+query CDF mixture weight | Built-in pointwise wrappers achieve **`0/4,450` normal & `0/4,350` anomaly flips across all 6 contexts** ($\max|\Delta|\le 3.33\times 10^{-16}$ DIF; `0` ECOD/COPOD), stabilizing 5% detection at `42.34%` DIF / `35.03%` ECOD / `37.36%` COPOD |
| **5-seed Multi-Architecture Neural SBI & SBC** (4 `sbibm` tasks, **160 NPEs / 840,000 paired evals**: 80 MDNs + 80 RQ-NSFs) | Cross-standardization dominates both families (**`+40.14/+49.80 pp`** MDN, **`+43.24/+44.78 pp`** RQ-NSF); naive equal-bin SBC inflates null $\chi^2_{27}$ (`129.75` MDN / `191.44` RQ-NSF) | Exact 5-seed matched neural nulls recover **`5.05 ± 0.13%`** (MDN, discrete-null SBC $\chi^2_{27}=15.64, p=0.959$) and **`5.09 ± 0.09%`** (RQ-NSF, $\chi^2_{27}=37.37, p=0.088$); RQ-NSF lifts holdout LOO KDE `3.92% -> 4.67%` and attenuates posterior variance shrinkage (`0.958 -> 0.979`) |

![ML ecosystem audit: PyOD 3.6.9 six-context batch invariance and 160-model 5-seed MDN/RQ-NSF neural SBI & SBC](paper/preprint/figures/ml_ecosystem_pyod_and_neural_sbi.png)

![Clustered missing-mass diagnostics and three-valued feasibility frontier across California and Italy ETAS banks](paper/preprint/figures/clustered_missing_mass_and_pareto.png)

**Scope and caveats.** Exact calibration holds under exchangeability of a correct model; `Theorem 1` assumes independent placement and bounded concentration, `Theorem 2(i)` requires exchangeability, and real-day earthquake rates are descriptive. Post-hoc audits (masked ETAS power loss, Italy equal-realized-null curve, and normalized STPP refit) are explicitly labeled post hoc alongside the prespecified `-2.64 pp` Italian contrast miss. All findings audit statistical evaluation procedures rather than endorsing or ranking any forecasting model.

## Repository layout

| Path | Contents |
|---|---|
| `src/finiterank/` | Public `finiterank` v0.3.0 package (`spatial_rank.py` pure-stdlib core + `ecod_single_point_scores`, `copod_single_point_scores`, `catalog_singleton_diagnostics`, `feasibility_hybrid_bins`; `calibration.py`; `ensemble_audit.py`) |
| `examples/` | [Three fast self-contained runnable demos](examples/README.md) (`spatial_rank_demo.py`, `budget_sweep_demo.py`, `anomaly_cutoff_demo.py`) |
| `tests/` | Unit tests (77 active checks + 3 optional native pyCSEP checks) covering pure-stdlib `-S` isolation, exact-rational boundaries, LOO/Brier/Mondrian/feasibility-hybrid ranks, singleton diagnostics, pointwise ECOD/COPOD batch invariance, and `split_rank` |
| `data/attributed/` | Verbatim UCI Statlog Landsat & Shuttle archives plus third-party attribution notices (`ISIDE.md`, `LANDSAT.md`, `SHUTTLE.md`) |
| `paper/` | [Signed preprint (`paper/preprint/`: 47-page PDF, LaTeX sources, 6 figures, 30 numbered tables, `EXTENDED_AUDITS.md`, `claims.csv`, `PROVENANCE.md`, `REPRODUCE.md`) and bilingual 1080p walkthrough videos (`paper/video/`)](paper/README.md) |
| `docs/` | [Reproduction guide](docs/reproducing.md) covering local demos vs. unified offline verification (`verify_submission.py`) and full Zenodo archive replay |
| `site/` | Bilingual GitHub Pages homepage source (`sh site/build.sh` builds `_site/`) |
| `.github/workflows/` | Automated tests + example smoke tests (`tests.yml`) and GitHub Pages deployment (`pages.yml`) |

## Citation

Xiaofeng Shi, Qian Kou, and Hua Zhou. *Auditing Rank-Based Evaluation with Finite Reference Banks*. [arXiv:2612.21959](https://arxiv.org/abs/2612.21959), 2026. ([PDF](https://arxiv.org/pdf/2612.21959) · [CITATION.cff](CITATION.cff))

```bibtex
@misc{shi2026auditing,
  title         = {Auditing Rank-Based Evaluation with Finite Reference Banks},
  author        = {Shi, Xiaofeng and Kou, Qian and Zhou, Hua},
  year          = {2026},
  eprint        = {2612.21959},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.21959}
}
```

## License

Code (`src/`, `examples/`, `tests/`): MIT License (`LICENSE`). Paper, figures, and tables (`paper/`): CC BY 4.0 (`LICENSE-paper`). Third-party dataset credits, upstream licenses, and the explicit SMASH non-redistribution notice are in [`NOTICE`](NOTICE).
