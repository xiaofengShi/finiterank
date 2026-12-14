# Runnable Examples

All three demos run directly on a fresh clone with only `numpy` and `scipy` installed (no `pyCSEP`, `PyOD`, or network downloads required):

```bash
pip install -e ".[array]"
python examples/spatial_rank_demo.py
python examples/budget_sweep_demo.py
python examples/anomaly_cutoff_demo.py
```

| Script | What it demonstrates |
| --- | --- |
| [`spatial_rank_demo.py`](spatial_rank_demo.py) | `loo_scores`, `loo_brier_scores`, Theorem 2 `catalog_singleton_diagnostics`, Proposition 6 `feasibility_hybrid_bins`, exact-rational `[0, 1/40]` boundary classification, and the sparse count-shift control (`Uniform lambda=2 -> 4`). |
| [`budget_sweep_demo.py`](budget_sweep_demo.py) | Re-implements native S-test mechanics (reuse + silent event removal + inclusive ties) across reference budgets and contrasts them with `finiterank` independent-split and symmetric LOO repairs. |
| [`anomaly_cutoff_demo.py`](anomaly_cutoff_demo.py) | Runs on the bundled verbatim UCI Statlog Landsat 36D archive (`data/attributed/statlog_landsat.zip`): Mode I KDE self-kernel reuse vs. `split_rank`, and Mode IIIa transductive ECOD batch leakage vs. built-in pointwise `ecod_single_point_scores` / `copod_single_point_scores` + `split_rank`. |
