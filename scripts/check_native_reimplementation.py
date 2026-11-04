"""Re-implement the pyCSEP 0.6.3 catalog spatial test from its formulas and compare
with the frozen native p-values of the R18 panel records.

The panel generators are reused from the project (they are not under test); the
scoring, event-removal branch and empirical quantile are written here without
calling pyCSEP. Arithmetic mirrors pyCSEP so that exact ties survive.
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import draw_counts, scenario_probabilities  # noqa: E402

GRID = None


class Grid:
    """Only the cell midpoints are needed by scenario_probabilities."""

    def __init__(self, points):
        self.points = points

    def midpoints(self):
        return self.points


def row_score(data, log_norm_at_cells):
    # pyCSEP: numpy.sum(gridded[idx] * numpy.log(norm[idx])) / n_events, with idx in cell order
    return np.sum(data * log_norm_at_cells) / np.sum(data)


def native_reimplementation(pooled, observation):
    n_cat = pooled.shape[0]
    totals = np.asarray(pooled.sum(axis=0)).ravel().astype(float)
    rates = totals / n_cat
    norm = rates / np.sum(rates)
    pooled = pooled.tocsr()
    pooled.sort_indices()
    with np.errstate(divide='ignore'):
        log_norm = np.log(norm)
    scores = []
    for i in range(n_cat):
        start, stop = pooled.indptr[i], pooled.indptr[i + 1]
        if stop > start:
            cells = pooled.indices[start:stop]
            scores.append(row_score(pooled.data[start:stop].astype(float), log_norm[cells]))
    scores = np.asarray(scores)
    obs = np.asarray(observation.todense()).ravel().astype(float)
    idx = obs != 0
    with np.errstate(divide='ignore'):
        obs_score = np.sum(obs[idx] * np.log(norm[idx])) / np.sum(obs)
    status, removed = 'normal', 0
    if obs_score == -np.inf:
        good = rates != 0
        sub_obs, sub_rates = obs[good], rates[good]
        removed = int(obs.sum() - sub_obs.sum())
        status = 'undersampled'
        if sub_obs.sum() == 0:
            obs_score = np.nan
        else:
            sub_norm = sub_rates / np.sum(sub_rates)
            sub_idx = sub_obs != 0
            obs_score = np.sum(sub_obs[sub_idx] * np.log(sub_norm[sub_idx])) / np.sum(sub_obs)
    if np.isnan(obs_score):
        return dict(status='not-valid', p=None, m=len(scores), removed=removed,
                    below=None, ties=None, obs_score=None)
    below = int(np.count_nonzero(scores < obs_score))
    ties = int(np.count_nonzero(scores == obs_score))
    p = (below + ties) / float(len(scores))
    return dict(status=status, p=p, m=len(scores), removed=removed, below=below, ties=ties,
                obs_score=float(obs_score))


def build_panel(row, source):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(row['seed']).spawn(7)]
    if source == 'power':
        probabilities = scenario_probabilities(GRID, 'hotspot', 0.8)
        obs_probabilities = scenario_probabilities(GRID, 'hotspot', row['observed_hotspot_mass'])
        obs_rate = row['rate']
    else:
        probabilities = scenario_probabilities(GRID, row['spatial'])
        obs_probabilities = (scenario_probabilities(GRID, 'hotspot', .4)
                             if row['kind'] == 'spatial_shift' else probabilities)
        obs_rate = 40 if row['kind'] == 'count_shift' else row['rate']
    a = draw_counts(streams[0], row['k'], row['rate'], probabilities)
    b = draw_counts(streams[1], row['k'], row['rate'], probabilities)
    observation = draw_counts(streams[2], 1, obs_rate, obs_probabilities)
    while observation.sum() == 0:
        observation = draw_counts(streams[2], 1, obs_rate, obs_probabilities)
    return sparse.vstack([a, b], format='csr'), observation


def init(points):
    global GRID
    GRID = Grid(points)


def check(item):
    source, line_no, row = item
    pooled, observation = build_panel(row, source)
    mine = native_reimplementation(pooled, observation)
    frozen = row['native']
    same = (mine['status'] == frozen['status'] and mine['p'] == frozen['p']
            and mine['m'] == frozen['calibration_nonempty']
            and mine['removed'] == frozen['removed_observation_events']
            and int(observation.sum()) == row['observed_events'])
    cell = (source, row.get('kind', 'power'), row.get('spatial', row.get('observed_hotspot_mass')),
            row['rate'], row['k'])
    return dict(source=source, line=line_no, cell=cell, same=same, mine=mine, frozen=frozen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from csep.core import regions
    points = regions.california_relm_region().midpoints()
    runs = dict(primary='catalog_calibration_formal_20261027_v2',
                budget='catalog_10000_budget_20261027_v2',
                power='catalog_power_curve_20261027_v1')
    items = []
    for source, run in runs.items():
        lines = (ROOT / 'results/runs' / run / 'panels.jsonl').read_text().splitlines()
        for i, line in enumerate(lines[:args.limit]):
            items.append((source, i, json.loads(line)))
    # Large panels first so the pool finishes evenly.
    items.sort(key=lambda it: -it[2]['k'])
    results = []
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(points,)) as pool:
        for result in pool.map(check, items, chunksize=8):
            results.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'comparison.jsonl').open('w') as stream:
        for r in results:
            stream.write(json.dumps(dict(r, cell=list(r['cell']))) + '\n')
    summary = defaultdict(lambda: dict(panels=0, identical=0, valid=0, reject_inclusive=0,
                                       reject_strict=0, reject_midrank=0, tied_panels=0))
    for r in results:
        s = summary[str(r['cell'])]
        s['panels'] += 1
        s['identical'] += r['same']
        m = r['mine']
        if m['p'] is not None:
            s['valid'] += 1
            s['reject_inclusive'] += m['p'] < .05
            s['reject_strict'] += m['below'] / m['m'] < .05
            s['reject_midrank'] += (m['below'] + .5 * m['ties']) / m['m'] < .05
            s['tied_panels'] += m['ties'] > 0
    out = dict(total=len(results), identical=sum(r['same'] for r in results), cells=summary)
    (args.output / 'summary.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(total=out['total'], identical=out['identical']), indent=1))
    for cell, s in sorted(summary.items()):
        print(cell, s)


if __name__ == '__main__':
    main()
