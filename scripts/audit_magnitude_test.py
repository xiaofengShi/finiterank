"""Same-panel audit of the pyCSEP 0.6.3 catalog magnitude test (M-test) and the split/symmetric repairs.

Exploratory, specified after the spatial same-panel results. Each panel draws banks A, B (K catalogs)
and a nonempty observation from a Gutenberg-Richter law; all arms see the same draws.
Native: actual pyCSEP magnitude_test on A+B, decision quantile[0] < alpha (upper tail, as pyCSEP plots it).
The native statistic is re-implemented here and must match pyCSEP on every panel.
Repairs score magnitude-bin histograms with the smoothed mean log probability (ensemble_audit).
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
from wellworld.events.ensemble_audit import spatial_ensemble_audit  # noqa: E402

DESIGN = dict(
    seed_root=261030005, alpha=.05, magnitude_min=2.5, magnitude_max=7.65, bin_width=.1,
    scenarios=[dict(id='null_2', kind='null', rate=2, b=1.0), dict(id='null_20', kind='null', rate=20, b=1.0),
               dict(id='shift_2', kind='b_shift', rate=2, b=1.0, observed_b=.8),
               dict(id='shift_20', kind='b_shift', rate=20, b=1.0, observed_b=.8)],
    budgets_k=[256, 5000], null_panels=2000, alternative_panels=1000,
    status='exploratory; specified after the spatial same-panel results, before any M-test panel')
REGION = None


def region():
    global REGION
    if REGION is None:
        from csep.core import regions
        REGION = regions.create_space_magnitude_region(
            regions.california_relm_region(), regions.magnitude_bins(DESIGN['magnitude_min'], DESIGN['magnitude_max'], DESIGN['bin_width']))
    return REGION


def draw(rng, n_catalogs, rate, b):
    sizes = rng.poisson(rate, n_catalogs)
    total = int(sizes.sum())
    mags = DESIGN['magnitude_min'] + rng.exponential(1 / (b * np.log(10)), total)
    while np.any(mags >= DESIGN['magnitude_max'] - 1e-9):
        bad = mags >= DESIGN['magnitude_max'] - 1e-9
        mags[bad] = DESIGN['magnitude_min'] + rng.exponential(1 / (b * np.log(10)), int(bad.sum()))
    return sizes, mags


def catalogs(sizes, mags, rng):
    from csep.core.catalogs import CSEPCatalog
    points = region().midpoints()
    start = int(datetime(2007, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    out, offset = [], 0
    for i, n in enumerate(sizes):
        data = np.zeros(n, dtype=CSEPCatalog.dtype)
        cells = rng.integers(0, len(points), n)
        data['id'] = np.arange(n).astype(str)
        data['origin_time'] = start + rng.integers(0, 86400000, n)
        data['longitude'], data['latitude'] = points[cells, 0], points[cells, 1]
        data['magnitude'] = mags[offset:offset + n]
        offset += n
        out.append(CSEPCatalog(data=data, catalog_id=i, region=region(), name=f'c{i}', compute_stats=False))
    return out


def native_d(hist, union, n_obs):
    # pyCSEP: cumulative_square_diff(log10(h * n_obs/n + 1), log10(union * n_obs/N_union + 1))
    n = hist.sum()
    return np.sum((np.log10(union * (n_obs / union.sum()) + 1) - np.log10(hist * (n_obs / n) + 1)) ** 2)


def panel(task):
    from csep.core.catalog_evaluations import magnitude_test
    from csep.core.forecasts import CatalogForecast
    scenario, k, repetition = task
    index = [s['id'] for s in DESIGN['scenarios']].index(scenario['id'])
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence([DESIGN['seed_root'], index, k, repetition]).spawn(7)]
    sa, ma = draw(streams[0], k, scenario['rate'], scenario['b'])
    sb, mb = draw(streams[1], k, scenario['rate'], scenario['b'])
    so, mo = draw(streams[2], 1, scenario['rate'], scenario.get('observed_b', scenario['b']))
    while so.sum() == 0:
        so, mo = draw(streams[2], 1, scenario['rate'], scenario.get('observed_b', scenario['b']))
    cats = catalogs(np.concatenate([sa, sb]), np.concatenate([ma, mb]), streams[3])
    observed = catalogs(so, mo, streams[3])[0]
    start = datetime(2007, 1, 1, tzinfo=timezone.utc)
    forecast = CatalogForecast(catalogs=cats, n_cat=len(cats), region=region(), name='known',
                               start_time=start, end_time=start + timedelta(days=1))
    with redirect_stdout(io.StringIO()):
        result = magnitude_test(forecast, observed, verbose=False)
    hists = np.array([c.magnitude_counts() for c in cats], dtype=float)
    obs_hist = np.asarray(observed.magnitude_counts(), dtype=float)
    if hists.sum() != len(ma) + len(mb) or obs_hist.sum() != len(mo):
        raise ValueError('Magnitude binning dropped events')
    union = np.asarray(forecast.expected_rates.magnitude_counts(), dtype=float)
    n_obs = obs_hist.sum()
    ref = np.array([native_d(h, union, n_obs) for h in hists if h.sum() > 0])
    obs_d = native_d(obs_hist, union, n_obs)
    p_native = float(result.quantile[0])
    p_mine = float(np.mean(ref >= obs_d))
    if not np.isclose(p_mine, p_native, rtol=0, atol=1e-12) or not np.isclose(obs_d, result.observed_statistic):
        raise ValueError(f'Native M re-implementation differs on {scenario["id"]} K={k} rep={repetition}')
    a = sparse.csr_matrix(hists[:k])
    b = sparse.csr_matrix(hists[k:])
    audit = spatial_ensemble_audit(a, b, sparse.csr_matrix(obs_hist[None, :]), streams[4].random(4))
    return dict(scenario=scenario['id'], k=k, repetition=repetition, observed_events=int(n_obs),
                native=p_native, native_strict=float(np.mean(ref > obs_d)),
                reuse_pooled=audit['reuse_pooled']['p'], independent=audit['independent']['p'],
                symmetric=audit['symmetric']['p'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=48)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'design.json').write_text(json.dumps(dict(DESIGN, started_utc=datetime.now(timezone.utc).isoformat()), indent=1) + '\n')
    tasks = [(s, k, r) for s in DESIGN['scenarios'] for k in DESIGN['budgets_k']
             for r in range(2 if args.pilot else DESIGN['null_panels'] if s['kind'] == 'null' else DESIGN['alternative_panels'])]
    tasks.sort(key=lambda t: -t[1])
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(panel, tasks, chunksize=2))
    (args.output / 'panels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    if args.pilot:
        print(json.dumps(dict(pilot_panels=len(rows), native_identical=len(rows)), indent=1))
        return
    cells = []
    for s in DESIGN['scenarios']:
        for k in DESIGN['budgets_k']:
            group = [r for r in rows if r['scenario'] == s['id'] and r['k'] == k]
            cell = dict(scenario=s['id'], kind=s['kind'], catalogs=2 * k, panels=len(group))
            for arm in ['native', 'native_strict', 'reuse_pooled', 'independent', 'symmetric']:
                ps = [r[arm] for r in group if r[arm] is not None]
                cell[arm] = dict(valid=len(ps), rejected=int(sum(p < DESIGN['alpha'] for p in ps)))
            cells.append(cell)
    (args.output / 'summary.json').write_text(json.dumps(dict(cells=cells, native_identical=len(rows),
        finished_utc=datetime.now(timezone.utc).isoformat()), indent=1) + '\n')
    for c in cells:
        print(json.dumps({k: (v['rejected'] / v['valid'] if isinstance(v, dict) else v) for k, v in c.items()}))


if __name__ == '__main__':
    main()
