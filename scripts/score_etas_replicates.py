"""Score independently replicated clustered ETAS nulls: 100 bank pairs, 10 pseudo-observations each.

Native results use the re-implementation that matched pyCSEP on every earlier panel; repairs use
spatial_ensemble_audit. Intervals bootstrap over bank pairs, the independent unit.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from wellworld.events.ensemble_audit import spatial_ensemble_audit  # noqa: E402
from check_native_reimplementation import native_reimplementation  # noqa: E402

POOL = ROOT / 'results/runs/etas_replicate_pool_20261030_v1'
ARMS = ['native', 'reuse_pooled', 'independent', 'symmetric']


def shard(index):
    from csep.core import regions
    from scipy import sparse
    from evaluate_native_catalogs import load_bank
    design = json.loads((POOL / 'design.json').read_text())
    region = regions.create_space_magnitude_region(regions.california_relm_region(), regions.magnitude_bins(2.5, 7.65, .1))
    counts = load_bank(POOL / f'shard_{index:02d}', design['catalogs_per_shard'], region)[1]
    k, n_obs, width = design['k'], design['observations_per_replicate'], 2 * design['k'] + design['observations_per_replicate']
    rows = []
    for local in range(design['catalogs_per_shard'] // width):
        replicate = 2 * index + local
        offset = local * width
        a, b = counts[offset:offset + k], counts[offset + k:offset + 2 * k]
        pooled = sparse.vstack([a, b], format='csr')
        for i in range(n_obs):
            obs = counts[offset + 2 * k + i]
            row = dict(replicate=replicate, observation=i, events=int(obs.sum()))
            if obs.sum() > 0:
                rng = np.random.default_rng(np.random.SeedSequence([261030200, replicate, i]))
                audit = spatial_ensemble_audit(a, b, obs, rng.random(4))
                native = native_reimplementation(pooled, obs)
                row.update(native=native['p'], native_status=native['status'],
                           **{arm: audit[arm]['p'] for arm in ['reuse_pooled', 'independent', 'symmetric']})
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = json.loads((POOL / 'design.json').read_text())
    with ProcessPoolExecutor(25) as pool:
        rows = [r for result in pool.map(shard, range(design['shards'])) for r in result]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    applicable = [r for r in rows if r['events'] > 0]
    replicates = sorted({r['replicate'] for r in rows})
    rng = np.random.default_rng(261030201)
    draws = rng.integers(0, len(replicates), size=(2000, len(replicates)))
    cells = {}
    for arm in ARMS:
        per = {rep: [r[arm] < .05 for r in applicable if r['replicate'] == rep and r[arm] is not None] for rep in replicates}
        rejected = np.array([sum(per[rep]) for rep in replicates])
        valid = np.array([len(per[rep]) for rep in replicates])
        boot = rejected[draws].sum(axis=1) / valid[draws].sum(axis=1)
        cells[arm] = dict(rejected=int(rejected.sum()), valid=int(valid.sum()),
                          invalid=len(applicable) - int(valid.sum()), rate=float(rejected.sum() / valid.sum()),
                          bootstrap_95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))])
    summary = dict(replicates=len(replicates), observations=len(rows), applicable=len(applicable),
                   inapplicable_empty=len(rows) - len(applicable), cells=cells,
                   undersampled=sum(r.get('native_status') == 'undersampled' for r in applicable),
                   scope='100 independently generated ETAS bank pairs (K=256), 10 pseudo-observations each; bootstrap over bank pairs')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
