"""Exploratory post-hoc audit: does the pyCSEP catalog pseudo-likelihood (PL) test control its null rejection rate?

Same generators and panel streams as the same-panel experiment, fresh seed base, native pyCSEP 0.6.3 call only.
Specified after the same-panel results; reported as exploratory.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime, timezone, timedelta
import io
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from wellworld.events.catalog_calibration import draw_counts, make_catalogs, scenario_probabilities  # noqa: E402
from run_catalog_calibration import region  # noqa: E402

SEED = 261030004
NULLS = [('uniform', 2), ('hotspot', 2), ('uniform', 20), ('hotspot', 20)]
DESIGN = {256: 2000, 5000: 1000}


def panel(task):
    from csep.core.catalog_evaluations import pseudolikelihood_test
    from csep.core.forecasts import CatalogForecast
    spatial, rate, k, repetition = task
    seed = np.random.SeedSequence([SEED, NULLS.index((spatial, rate)), k, repetition])
    streams = [np.random.default_rng(s) for s in seed.spawn(7)]
    grid = region()
    probabilities = scenario_probabilities(grid, spatial)
    a = draw_counts(streams[0], k, rate, probabilities)
    b = draw_counts(streams[1], k, rate, probabilities)
    observation = draw_counts(streams[2], 1, rate, probabilities)
    while observation.sum() == 0:
        observation = draw_counts(streams[2], 1, rate, probabilities)
    catalogs = make_catalogs(sparse.vstack([a, b], format='csr'), grid, streams[3])
    observed = make_catalogs(observation, grid, streams[3])[0]
    start = datetime(2007, 1, 1, tzinfo=timezone.utc)
    forecast = CatalogForecast(catalogs=catalogs, n_cat=len(catalogs), region=grid, name='known',
                               start_time=start, end_time=start + timedelta(days=1))
    with redirect_stdout(io.StringIO()):
        result = pseudolikelihood_test(forecast, observed, verbose=False)
    if result is None or result.status == 'not-valid':
        return dict(spatial=spatial, rate=rate, k=k, valid=False, status=None if result is None else result.status)
    return dict(spatial=spatial, rate=rate, k=k, valid=True, status=result.status, p=float(result.quantile[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=48)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [(s, r, k, i) for k, n in DESIGN.items() for s, r in NULLS for i in range(n)]
    tasks.sort(key=lambda t: -t[2])
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(panel, tasks, chunksize=4))
    (args.output / 'panels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    cells = []
    for k in DESIGN:
        for s, r in NULLS:
            group = [x for x in rows if x['spatial'] == s and x['rate'] == r and x['k'] == k]
            valid = [x['p'] for x in group if x['valid']]
            cells.append(dict(spatial=s, rate=r, catalogs=2 * k, panels=len(group), invalid=len(group) - len(valid),
                              rejected=int(sum(p < .05 for p in valid)), valid=len(valid),
                              undersampled=sum(x['status'] == 'undersampled' for x in group)))
    (args.output / 'summary.json').write_text(json.dumps(dict(cells=cells, seed_root=SEED, rule='quantile[1] < 0.05',
        status='exploratory, specified after the same-panel results'), indent=1) + '\n')
    for c in cells:
        print(json.dumps(c))


if __name__ == '__main__':
    main()
