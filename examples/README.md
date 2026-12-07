# Runnable Examples

Every script in this directory runs directly from a fresh clone of `finiterank` using only `numpy` and `scipy` (no external downloads or `pyCSEP` installation required):

| Script | What it demonstrates | Typical runtime |
|---|---|---|
| [`spatial_rank_demo.py`](spatial_rank_demo.py) | Core `finiterank` API (`loo_scores`, `loo_brier_scores`, `stratified_rank`, exact-rational three-valued verdicts, abstention causes) plus a live pure count-shift control comparing pooled vs. exact-count LOO Brier | < 1 s |
| [`budget_sweep_demo.py`](budget_sweep_demo.py) | Native S-test reference reuse, event removal, and ties across simulation budgets vs. `FiniteRank`'s independent-split and symmetric LOO repairs | ~1–2 s |
| [`anomaly_cutoff_demo.py`](anomaly_cutoff_demo.py) | Continuous fixed-$\alpha$ anomaly cutoffs on the bundled verbatim UCI Statlog Landsat 36D archive (`data/attributed/statlog_landsat.zip`): KDE self-kernel collapse and transductive ECOD mixed-batch collapse vs. single-point `finiterank.split_rank` | ~1–2 s |

```bash
pip install -e ".[array]"
python examples/spatial_rank_demo.py
python examples/budget_sweep_demo.py
python examples/anomaly_cutoff_demo.py
```

For full offline replay of all frozen benchmark banks (92k synthetic panels, California & Italy ETAS archives, 30-split seven-detector PyOD audit, and all 9 publication figures), see [`docs/reproducing.md`](../docs/reproducing.md).
