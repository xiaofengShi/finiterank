"""Catalog-CSEP calibration with independent density and calibration ensembles."""
from contextlib import redirect_stdout
from datetime import datetime, timezone, timedelta
import io

import numpy as np
from scipy import sparse


def probability_map(counts, pseudocount=1.0):
    totals = np.asarray(counts.sum(axis=0)).ravel().astype(float)
    return (totals + pseudocount / len(totals)) / (totals.sum() + pseudocount)


def spatial_scores(counts, probabilities):
    sizes = np.asarray(counts.sum(axis=1)).ravel()
    with np.errstate(divide='ignore', invalid='ignore'):
        scores = np.asarray(counts @ np.log(probabilities)).ravel() / sizes
    return scores, sizes


def randomized_rank(calibration_scores, observed_score, uniform):
    scores = np.asarray(calibration_scores)
    if not len(scores):
        return None
    if not np.isfinite(observed_score) or not np.isfinite(scores).all():
        raise ValueError('Randomized rank requires finite scores of nonempty catalogs')
    if not 0 <= uniform < 1:
        raise ValueError('Tie randomizer must lie in [0, 1)')
    below = np.count_nonzero(scores < observed_score)
    equal = np.count_nonzero(scores == observed_score)
    return float((below + uniform * (equal + 1)) / (len(scores) + 1))


def draw_counts(rng, n_catalogs, rate, probabilities):
    sizes = rng.poisson(rate, n_catalogs)
    catalog_ids = np.repeat(np.arange(n_catalogs), sizes)
    cells = rng.choice(len(probabilities), size=int(sizes.sum()), p=probabilities)
    counts = sparse.coo_matrix((np.ones(len(cells), dtype=np.int64), (catalog_ids, cells)),
                               shape=(n_catalogs, len(probabilities))).tocsr()
    return counts


def scenario_probabilities(region, spatial, hotspot_mass=.8):
    points = region.midpoints()
    size = len(points)
    if spatial == 'uniform':
        return np.full(size, 1 / size)
    if spatial != 'hotspot':
        raise ValueError(f'Unknown spatial scenario: {spatial}')
    # Coordinate ordering is fixed independently of any generated outcomes.
    order = np.lexsort((points[:, 1], points[:, 0]))
    n_hot = int(np.ceil(.1 * size))
    probabilities = np.full(size, (1 - hotspot_mass) / (size - n_hot))
    probabilities[order[:n_hot]] = hotspot_mass / n_hot
    return probabilities


def make_catalogs(counts, region, rng):
    from csep.core.catalogs import CSEPCatalog

    points = region.midpoints()
    start_epoch = int(datetime(2007, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    catalogs = []
    for i in range(counts.shape[0]):
        row = counts.getrow(i)
        cells = np.repeat(row.indices, row.data.astype(int))
        data = np.zeros(len(cells), dtype=CSEPCatalog.dtype)
        data['id'] = np.arange(len(cells)).astype(str)
        data['origin_time'] = start_epoch + rng.integers(0, 86400000, len(cells))
        data['longitude'] = points[cells, 0]
        data['latitude'] = points[cells, 1]
        data['magnitude'] = 2.55
        catalogs.append(CSEPCatalog(data=data, catalog_id=i, region=region,
                                    name=f'catalog_{i}', compute_stats=False))
    return catalogs


def native_spatial(counts, observation, region, rng, include_number=False):
    from csep.core.catalog_evaluations import number_test, spatial_test
    from csep.core.forecasts import CatalogForecast

    catalogs = make_catalogs(counts, region, rng)
    observed = make_catalogs(observation, region, rng)[0]
    start = datetime(2007, 1, 1, tzinfo=timezone.utc)
    forecast = CatalogForecast(catalogs=catalogs, n_cat=len(catalogs), region=region,
                               name='known_generator', start_time=start, end_time=start + timedelta(days=1))
    with redirect_stdout(io.StringIO()):
        result = spatial_test(forecast, observed, verbose=False)
        number = number_test(forecast, observed, verbose=False) if include_number else None
    totals = np.asarray(counts.sum(axis=0)).ravel()
    removed = int(observation[:, totals == 0].sum())
    p = float(result.quantile[1])
    valid = result.status != 'not-valid' and np.isfinite(p) and 0 <= p <= 1
    return dict(p=p if valid else None, status=result.status,
                calibration_nonempty=len(result.test_distribution),
                removed_observation_events=removed,
                number_quantile=[float(x) for x in number.quantile] if number is not None else None)


def panel(region, scenario, k, seed, pseudocount=1.0):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7)]
    probabilities = scenario_probabilities(region, scenario['spatial'])
    a = draw_counts(streams[0], k, scenario['rate'], probabilities)
    b = draw_counts(streams[1], k, scenario['rate'], probabilities)
    obs_probabilities = (scenario_probabilities(region, 'hotspot', .4)
                         if scenario['kind'] == 'spatial_shift' else probabilities)
    obs_rate = 40 if scenario['kind'] == 'count_shift' else scenario['rate']
    observation = draw_counts(streams[2], 1, obs_rate, obs_probabilities)
    while observation.sum() == 0:
        observation = draw_counts(streams[2], 1, obs_rate, obs_probabilities)
    pooled = sparse.vstack([a, b], format='csr')
    native = native_spatial(pooled, observation, region, streams[3],
                            include_number=scenario['kind'] == 'count_shift')
    density = probability_map(a, pseudocount)
    score_a, sizes_a = spatial_scores(a, density)
    score_b, sizes_b = spatial_scores(b, density)
    score_o, _ = spatial_scores(observation, density)
    p_reuse = randomized_rank(score_a[sizes_a > 0], score_o[0], streams[4].random())
    p_split = randomized_rank(score_b[sizes_b > 0], score_o[0], streams[5].random())
    return dict(seed=int(seed), k=int(k), kind=scenario['kind'], rate=scenario['rate'],
                spatial=scenario['spatial'], observed_events=int(observation.sum()),
                empty_a=int(np.count_nonzero(sizes_a == 0)), empty_b=int(np.count_nonzero(sizes_b == 0)),
                m_a=int(np.count_nonzero(sizes_a > 0)), m_b=int(np.count_nonzero(sizes_b > 0)),
                native=native, matched_reuse_p=p_reuse, independent_p=p_split)
