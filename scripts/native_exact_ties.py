"""Recount the native comparison of the sparse same-panel null cells in exact arithmetic.

Regenerates every valid panel of the rate-2 null cells at 512 catalogs from its recorded seed
and compares scores as products of integer pooled counts (S_a <= S_b iff P_a^{n_b} <= P_b^{n_a}),
then contrasts the exact below/tie counts and decisions with pyCSEP's floating-point record.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import draw_counts, scenario_probabilities  # noqa: E402

CELLS = [('null_uniform_2', 'uniform'), ('null_hotspot_2', 'hotspot')]
PROBABILITIES = {}


def init():
    from csep.core import regions
    region = regions.california_relm_region()
    for _, spatial in CELLS:
        PROBABILITIES[spatial] = scenario_probabilities(region, spatial)


def recount(record):
    p = PROBABILITIES[dict(CELLS)[record['scenario_id']]]
    k, rate = record['k'], 2
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(record['seed']).spawn(7)]
    a = draw_counts(streams[0], k, rate, p)
    b = draw_counts(streams[1], k, rate, p)
    obs = draw_counts(streams[2], 1, rate, p)
    while obs.sum() == 0:
        obs = draw_counts(streams[2], 1, rate, p)
    pooled = sparse.vstack([a, b], format='csr')
    totals = np.asarray(pooled.sum(axis=0)).ravel().astype(int)

    def key(cells, counts):
        product = 1
        for j, c in zip(cells, counts):
            product *= int(totals[j]) ** int(c)
        return product, int(sum(counts))
    o = obs.tocsr()
    kept = [(j, c) for j, c in zip(o.indices, o.data) if totals[j] > 0]
    po, no = key([j for j, _ in kept], [c for _, c in kept])
    below = ties = m = 0
    for i in range(pooled.shape[0]):
        s, e = pooled.indptr[i], pooled.indptr[i + 1]
        if e == s:
            continue
        m += 1
        pi, ni = key(pooled.indices[s:e], pooled.data[s:e])
        left, right = pi ** no, po ** ni
        below += left < right
        ties += left == right
    if m != record['native']['calibration_nonempty']:
        raise ValueError('regenerated panel differs from the record')
    return dict(scenario=record['scenario_id'], m=m, exact_below=below, exact_ties=ties,
                float_below=record['native_below'], float_ties=record['native_ties'],
                exact=dict(native=(below + ties) / m < .05, native_strict=below / m < .05,
                           native_midrank=(below + ties / 2) / m < .05),
                pycsep=dict(native=record['p']['native'] < .05, native_strict=record['p']['native_strict'] < .05,
                            native_midrank=record['p']['native_midrank'] < .05))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=64)
    args = parser.parse_args()
    records = [json.loads(line) for line in open(ROOT / 'results/runs/catalog_same_panel_repair_20261030_v1/panels.jsonl')]
    chosen = [r for r in records if r['scenario_id'] in dict(CELLS) and r['k'] == 256 and r['native']['p'] is not None]
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        rows = list(pool.map(recount, chosen, chunksize=16))
    summary = {}
    for scenario, _ in CELLS:
        part = [r for r in rows if r['scenario'] == scenario]
        summary[scenario] = dict(
            valid_panels=len(part),
            panels_float_below_exceeds_exact=sum(r['float_below'] > r['exact_below'] for r in part),
            panels_float_ties_differ=sum(r['float_ties'] != r['exact_ties'] for r in part),
            max_references_moved=max(abs(r['float_below'] - r['exact_below']) for r in part),
            **{f'{rule}_{kind}_rejected': sum(r[kind][rule] for r in part)
               for rule in ['native', 'native_strict', 'native_midrank'] for kind in ['exact', 'pycsep']})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
