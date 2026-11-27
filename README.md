# QuakeRank

Calibrated spatial consistency tests for earthquake forecasts: a drop-in rank repair for
the pyCSEP catalog S-test.

**English** · [简体中文](README.zh.md)

[![Evidence DOI](https://img.shields.io/badge/evidence-10.5281%2Fzenodo.23943525-blue)](https://doi.org/10.5281/zenodo.23943525)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Paper license: CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey)](LICENSE-paper)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

**[Homepage](https://xiaofengshi.github.io/quakerank/)** ·
**[Paper (PDF)](paper/r18_preprint_20261104_v1/manuscript.pdf)** ·
**[Reproduce the results](docs/reproducing.md)**

*A Correct Forecast Can Fail Its Own Test: Diagnosing and Repairing Finite-Simulation
Spatial Consistency Tests for Earthquake Forecasts.* Xiaofeng Shi and Hua Zhou, Beijing
Academy of Artificial Intelligence.

## Video summary

[![Silent preview of the video summary; click to open the full video with sound](paper/video/teaser_en.gif)](paper/video/correct_forecast_paper_video.mp4)

A silent preview. Open the full three-minute video with sound:
**[English](paper/video/correct_forecast_paper_video.mp4)** ·
**[中文](paper/video/correct_forecast_paper_video_zh.mp4)** ·
[subtitles and scripts](paper/video/)

## The problem

Generative earthquake forecasts are evaluated by simulating a finite set of catalogs and
asking whether the observed catalog looks like one of them. pyCSEP's catalog spatial test
does not control its false-rejection rate in this setting, even when the forecast is the
data-generating law. Three mechanisms explain why:

- **Reuse:** simulated catalogs are scored against a density fitted on themselves.
- **Removal:** observed events in unsampled cells are silently deleted.
- **Ties:** an inclusive tie rule decides most outcomes at daily rates.

An asymptotic law with those three terms and no fitted constant predicts every null
rejection and invalid rate of the frozen experiment within 1.1 points, with ties counted
in exact arithmetic.

The repair is to treat the observation like one more simulated catalog. An independent
split and a symmetric leave-one-catalog-out rank are both exactly valid under
exchangeability, at every simulation budget.

## Main results

Rejection rate at nominal 5%, among valid results unless noted.

| Setting | Native pyCSEP | Repairs |
|---|---|---|
| Correct uniform forecast, 10,000 catalogs | 22% | calibrated |
| All 8 null cells of the 92,000-panel experiment (16 repair rates) | 0.0–68.8% | 4.72–5.20% |
| ETAS pseudo-observations, California, 6,570 tests | 1.2%, 8.7% undefined | 4.9% split, 5.1% symmetric |
| ETAS pseudo-observations, Italy, 5,794 tests | 0.3%, 25.4% undefined | 4.8% split, 5.5% symmetric |

Against displaced forecasts, a post hoc comparison at matched size (native threshold
tuned to 5% on the correct model; California, 512 catalogs) shows that most of the
repairs' edge comes from random tie-breaking: shifted 0.5 degrees, the native test
rejects 25.9%, the symmetric repair 34.6%, and the symmetric repair without the random
draw 26.9%. Against over-concentrated forecasts the repairs still reject two to three
times as often (89.5% and 89.3% against 31.6%). Italy is similar. The preprint's 1.4 to
2.6 times ratio, which counted undefined native results as passes, is withdrawn.

The guarantee holds only when the forecast is correct. Part of the power comes from
random tie-breaking, so report the conservative rank (b+e+1)/(m+1) alongside the
randomized one. At daily rates even a calibrated test rarely detects a large shift. The
claims concern the evaluation procedure, not any forecasting model.

## Quick start

Python 3.10 or newer:

```bash
pip install -e ".[test]"
python -m pytest
```

Run both repairs on catalogs gridded as count matrices, one row per catalog:

```python
import numpy as np
from quakerank import spatial_ensemble_audit

rng = np.random.default_rng(0)
cells, rate = 7682, 20 / 7682
a = rng.poisson(rate, size=(256, cells))    # simulated catalogs, first half
b = rng.poisson(rate, size=(256, cells))    # simulated catalogs, second half
observed = rng.poisson(rate, size=(1, cells))

result = spatial_ensemble_audit(a, b, observed, uniforms=rng.random(4))
print(result['symmetric']['p'], result['independent']['p'])
```

`symmetric` and `independent` are the two repairs. `reuse` and `reuse_pooled` are the
in-sample controls and are not calibrated. Reject when `p` is below your level. `p` is
`None` when the test does not apply, for example on an empty observation; `reason`
says why.

## Repository layout

| Path | Contents |
|---|---|
| `src/quakerank/` | Public import for the repairs |
| `src/wellworld/` | Implementation, under the package name the frozen runners import |
| `scripts/` | Experiment runners, scoring, tables and figures, [indexed by stage](scripts/README.md) |
| `configs/` | Frozen protocols |
| `data/` | Italian catalog snapshot and prior-seed record |
| `paper/` | [Preprint, frozen manuscript, claim registry and video](paper/README.md) |
| `docs/` | [Reproduction guide](docs/reproducing.md) and protocol notes |
| `site/` | Source of the project homepage; `sh site/build.sh` assembles it in `_site/` |
| `tests/` | Unit tests, which need neither pyCSEP nor the evidence archive |
| `.github/workflows/` | Unit tests and homepage deployment |

File paths, including the flat `scripts/` folder, are part of the evidence chain: the
manifest, the seed record and the adapter name them, and some are pinned by hash.

## Reproducing the results

[docs/reproducing.md](docs/reproducing.md) maps every reported table and figure to its
scripts and config. It also covers pyCSEP 0.6.3, the real-forecast dependencies and how
to verify the evidence archive, which is published at
[10.5281/zenodo.23943525](https://doi.org/10.5281/zenodo.23943525).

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

Code: MIT (`LICENSE`). Manuscript, tables and figures: CC BY 4.0 (`LICENSE-paper`).
Third-party data credits and upstream sources are in `NOTICE`.
