"""Minimal reproduction for a pyCSEP issue: catalog spatial_test rejects a correct forecast too often.

Every simulated catalog and the observed catalog are drawn from the same law: Poisson(rate) events,
each placed uniformly at random on the RELM California cells. The forecast is therefore exactly
correct, and a 5% test should reject about 5% of observations. Depends only on numpy and pycsep.
--method loo scores the same draws with the proposed leave-one-catalog-out rank instead.

    python pycsep_issue_repro.py --catalogs 512 --rate 20 --trials 200 [--method loo]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io

import numpy as np

START = datetime(2007, 1, 1, tzinfo=timezone.utc)


def make_catalog(rng, rate, region, catalog_id):
    from csep.core.catalogs import CSEPCatalog
    points = region.midpoints()
    n = rng.poisson(rate)
    cells = rng.integers(0, len(points), n)
    data = np.zeros(n, dtype=CSEPCatalog.dtype)
    data['id'] = np.arange(n).astype(str)
    data['origin_time'] = int(START.timestamp() * 1000) + rng.integers(0, 86400000, n)
    data['longitude'], data['latitude'] = points[cells, 0], points[cells, 1]
    data['magnitude'] = 3.0
    return CSEPCatalog(data=data, catalog_id=catalog_id, region=region, name=f'c{catalog_id}', compute_stats=False)


def spatial_test_loo(forecast, observed_catalog, rng, pseudocount=1.0):
    """Proposed fix: score every catalog, the observation included, against the pooled
    density of all the others (pseudocount spread over cells), then rank the observation
    among the nonempty simulated catalogs with randomised ties. Exact under exchangeability."""
    counts = np.array([c.spatial_counts() for c in forecast] + [observed_catalog.spatial_counts()], dtype=float)
    total, sizes = counts.sum(axis=0), counts.sum(axis=1)
    prior = pseudocount / counts.shape[1]
    scores = np.full(len(counts), np.nan)
    for i in np.flatnonzero(sizes):
        idx = counts[i] > 0
        scores[i] = (np.sum(counts[i, idx] * np.log(total[idx] - counts[i, idx] + prior)) / sizes[i]
                     - np.log(total.sum() - sizes[i] + pseudocount))
    if sizes[-1] == 0:
        return 'not-valid', None
    reference = scores[:-1][~np.isnan(scores[:-1])]
    below, ties = np.sum(reference < scores[-1]), np.sum(reference == scores[-1])
    return 'normal', (below + rng.random() * (ties + 1)) / (len(reference) + 1)


def trial(args):
    seed, n_catalogs, rate, method = args
    from csep.core import regions
    from csep.core.catalog_evaluations import spatial_test
    from csep.core.forecasts import CatalogForecast
    region = regions.create_space_magnitude_region(regions.california_relm_region(), np.array([2.5]))
    rng = np.random.default_rng(seed)
    forecast = CatalogForecast(catalogs=[make_catalog(rng, rate, region, i) for i in range(n_catalogs)],
                               n_cat=n_catalogs, region=region, name='correct', start_time=START,
                               end_time=START + timedelta(days=1))
    observed = make_catalog(rng, rate, region, -1)
    while observed.event_count == 0:
        observed = make_catalog(rng, rate, region, -1)
    if method == 'loo':
        return spatial_test_loo(forecast, observed, rng)
    with redirect_stdout(io.StringIO()):
        result = spatial_test(forecast, observed, verbose=False)
    return result.status, result.quantile[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--catalogs', type=int, default=512)
    parser.add_argument('--rate', type=float, default=20)
    parser.add_argument('--trials', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261030)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--method', choices=['native', 'loo'], default='native')
    args = parser.parse_args()
    seeds = np.random.SeedSequence(args.seed).generate_state(args.trials)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(trial, [(int(s), args.catalogs, args.rate, args.method) for s in seeds]))
    valid = [p for status, p in results if status != 'not-valid']
    rejected = sum(p < .05 for p in valid)
    import csep
    print(f'pycsep {csep.__version__}, method={args.method}, catalogs={args.catalogs}, rate={args.rate}, trials={args.trials}')
    print(f'not-valid: {len(results) - len(valid)}, undersampled: {sum(s == "undersampled" for s, _ in results)}')
    print(f'rejected at 5%: {rejected}/{len(valid)} = {rejected / len(valid):.1%} (expected about 5%)')


if __name__ == '__main__':
    main()
