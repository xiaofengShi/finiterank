# Second-region (Italy) ETAS protocol notes

Frozen protocol: `configs/second_region_italy_etas_20261031.json` (commit 8f4a16e), committed before the
catalog was downloaded, the parameters were inverted or any forecast was generated. Deviations are recorded
here; the frozen file is never edited.

## Amendment 1 (2026-10-31): catalog download chunking

- The first download split the request window with `pd.date_range(start, end, freq='MS')`, which begins at
  the first month start after `start`. It therefore skipped 2005-04-16 to 2005-04-30 (80 events, all in the
  auxiliary source period, before the fit window and nine years before the first forecast day).
- The chunk edges now include `start` and `end` explicitly. The catalog was downloaded again before anything
  read it. The second file contains every event of the first plus exactly those 80 events.
- First file (kept for audit, not used): 57,852 events, sha256 `5d1b5d62…74936678`.
- Reference file: `data/italy/ingv_catalog_20261031.csv`, 57,932 events (18,999 with M >= 2.5),
  sha256 `d24e32b6613fe9f1ee8952b9136a3231cb62488bed915e9665f8df8690cc6b63`.

## Regression check of the generalised runner and scorer

- `run_long_window_etas.py` and `score_long_window_etas.py` gained `--config`; California defaults unchanged.
- Re-scoring the frozen California run with the generalised scorer reproduced
  `results/runs/long_window_etas_scoring_20261031_v1/summary.json` and `rows.jsonl` byte for byte.

## Inversion and generation

- Inversion: `run_italy_etas.py invert`, 229 s, 21 EM iterations, 4,282 target events (2006-2011, M >= 2.5,
  inside the CSEP-Italy boundary); parameters sha256 `141b469f…6cea2bd1`; b = 1.09, alpha = 1.33.
- Pilot (outside the run, seed 1, discarded): day 0 took 62 s at 0.40 GB peak; day 1698 (Amatrice) 106 s at 0.63 GB.
- Generation: `run_long_window_etas.py resume --config … --shards 8 --workers 60` on the eight dev hosts
  (CPU only), followed by a single-shard resume that writes `completed.json`.
