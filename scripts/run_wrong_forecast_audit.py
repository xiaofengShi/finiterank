"""Score spatially perturbed (known-wrong) ETAS banks against the unchanged correct-model pseudo-observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from wellworld.events.ensemble_audit import spatial_ensemble_audit  # noqa: E402
from check_native_reimplementation import native_reimplementation  # noqa: E402
from run_catalog_calibration import dump, sha  # noqa: E402

ARMS = ['native', 'independent', 'symmetric', 'symmetric_grid_0.5']
STATE = {}


def make_region(region_config):
    from csep.core import regions
    return regions.create_space_magnitude_region(
        getattr(regions, region_config.get('region', 'california_relm_region'))(),
        regions.magnitude_bins(*region_config.get('magnitude_bins', [2.5, 7.65, .1])))


def lattice(points):
    origin = points.min(axis=0)
    return np.rint((points - origin) / .1).astype(int), origin - .05


def neighbours(points, d):
    """CSR (indptr, indices) of the cells within Chebyshev distance d degrees of each cell."""
    ij, _ = lattice(points)
    index = {tuple(v): n for n, v in enumerate(ij)}
    r = int(round(d / .1))
    indptr, indices = [0], []
    for i, j in ij:
        indices += [index[(i + a, j + b)] for a in range(-r, r + 1) for b in range(-r, r + 1) if (i + a, j + b) in index]
        indptr.append(len(indices))
    return np.asarray(indptr), np.asarray(indices)


def blocks(points, d):
    _, origin = lattice(points)
    keys = np.floor((points[:, 0] - origin[0]) / d).astype(int) * 100000 + np.floor((points[:, 1] - origin[1]) / d).astype(int)
    _, block = np.unique(keys, return_inverse=True)
    return sparse.csr_matrix((np.ones(len(points)), (np.arange(len(points)), block)), shape=(len(points), block.max() + 1))


def perturb(counts, kind, rng, cells, near):
    counts = sparse.csr_matrix(counts)
    rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    rows = np.repeat(rows, counts.data.astype(int))
    events = np.repeat(counts.indices, counts.data.astype(int))
    if kind == 'uniform':
        moved = rng.integers(0, cells, len(events))
    else:
        indptr, indices = near[kind]
        start, size = indptr[events], indptr[events + 1] - indptr[events]
        moved = indices[start + np.floor(rng.random(len(events)) * size).astype(int)]
    return sparse.csr_matrix((np.ones(len(events), dtype=np.int64), (rows, moved)), shape=counts.shape)


def arms(a, b, obs, to_block, seed):
    uniforms = np.random.default_rng(seed).random(8)
    native = native_reimplementation(sparse.vstack([a, b], format='csr'), obs)
    audit = spatial_ensemble_audit(a, b, obs, uniforms[:4], 1.0)
    coarse = spatial_ensemble_audit((a @ to_block).astype(np.int64), (b @ to_block).astype(np.int64),
                                    (obs @ to_block).astype(np.int64), uniforms[4:], 1.0)
    return {'native': native['p'], 'native_status': native['status'], 'independent': audit['independent']['p'],
            'symmetric': audit['symmetric']['p'], 'symmetric_grid_0.5': coarse['symmetric']['p']}


def init(protocol, region_index):
    from evaluate_native_catalogs import catalog, load_bank
    entry = protocol['regions'][region_index]
    config = json.loads((ROOT / entry['config']).read_text())
    region = make_region(config)
    points = np.asarray(region.midpoints())
    STATE.update(protocol=protocol, region_index=region_index, entry=entry, config=config, region=region,
                 catalog=catalog, load_bank=load_bank, points=points,
                 near={f'box_{d:g}': neighbours(points, d) for d in (.2, .5)}, to_block=blocks(points, .5),
                 obs=pd.read_csv(ROOT / config['observations']))


def score(day):
    s, protocol, config = STATE, STATE['protocol'], STATE['config']
    k, n = config['k'], config['catalogs_per_day']
    _, counts, _ = s['load_bank'](ROOT / s['entry']['run'] / f'day_{day:04d}', n, s['region'])
    origin = pd.Timestamp(config['day_origin'])
    times = pd.to_datetime(s['obs']['time'], utc=True)
    frame = s['obs'][(times >= origin + pd.Timedelta(days=day)) & (times < origin + pd.Timedelta(days=day + 1))]
    real = sparse.csr_matrix(s['catalog'](frame, -1, s['region']).spatial_counts().reshape(1, -1))
    observations = [('pseudo', i, counts[2 * k + i]) for i in range(config['pseudo_observations_per_day'])]
    observations.append(('real', 0, real))
    rows = []
    for f, forecast in enumerate(protocol['forecasts']):
        a, b = counts[:k], counts[k:2 * k]
        if forecast != 'etas':
            rng = np.random.default_rng(np.random.SeedSequence([protocol['seed_base'], s['region_index'], day, f]))
            a, b = (perturb(x, forecast, rng, len(s['points']), s['near']) for x in (a, b))
        for o, (kind, index, obs) in enumerate(observations):
            row = dict(region=s['entry']['id'], day=day, forecast=forecast, kind=kind, index=index, events=int(obs.sum()))
            if obs.sum() > 0:
                row.update(arms(a, b, obs, s['to_block'], [protocol['seed_base'] + 1, s['region_index'], day, f, o]))
            rows.append(row)
    return rows


def rate(rows, arm, days, draws, alpha):
    by_day = {d: [r[arm] < alpha for r in rows if r['day'] == d and r.get(arm) is not None] for d in days}
    rejected = np.array([sum(by_day[d]) for d in days])
    valid = np.array([len(by_day[d]) for d in days])
    if valid.sum() == 0:
        return dict(rejected=0, valid=0)
    boot = rejected[draws].sum(axis=1) / np.maximum(valid[draws].sum(axis=1), 1)
    return dict(rejected=int(rejected.sum()), valid=int(valid.sum()), rate=float(rejected.sum() / valid.sum()),
                day_bootstrap_95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))])


def summarize(rows, protocol):
    out, passed = {}, True
    for r, entry in enumerate(protocol['regions']):
        part = [x for x in rows if x['region'] == entry['id']]
        days = sorted({x['day'] for x in part})
        draws = np.random.default_rng([protocol['seed_base'] + 2, r]).integers(0, len(days), size=(2000, len(days)))
        out[entry['id']] = {}
        for forecast in protocol['forecasts']:
            for kind in ['pseudo', 'real']:
                cell_rows = [x for x in part if x['forecast'] == forecast and x['kind'] == kind and x['events'] > 0]
                cell = dict(applicable=len(cell_rows),
                            native_not_valid=sum(x['native_status'] == 'not-valid' for x in cell_rows))
                cell.update({arm: rate(cell_rows, arm, days, draws, protocol['alpha']) for arm in ARMS})
                out[entry['id']][f'{forecast}|{kind}'] = cell
                if forecast == 'etas' and kind == 'pseudo':
                    for arm in ARMS[1:]:
                        lo, hi = cell[arm]['day_bootstrap_95']
                        passed &= lo <= protocol['alpha'] <= hi
    return dict(cells=out, calibration_passed=bool(passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='score only this many days per region (smoke run)')
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    dump(args.output / 'execution.json', dict(protocol=protocol, config_sha256=sha(args.config),
         code_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__).resolve(),
                      ROOT / 'src/wellworld/events/ensemble_audit.py', ROOT / 'scripts/check_native_reimplementation.py']},
         limit=args.limit, started_utc=datetime.now(timezone.utc).isoformat()))
    rows = []
    try:
        for r, entry in enumerate(protocol['regions']):
            config = json.loads((ROOT / entry['config']).read_text())
            days = [d for d in config['days'] if (ROOT / entry['run'] / f'day_{d:04d}' / 'completed.json').exists()]
            if not args.limit and len(days) != len(config['days']):
                raise ValueError(f'{entry["id"]}: {len(config["days"]) - len(days)} registered days lack a bank')
            days = days[:args.limit] if args.limit else days
            with ProcessPoolExecutor(protocol['workers'], mp_context=multiprocessing.get_context('spawn'),
                                     initializer=init, initargs=(protocol, r)) as pool:
                for result in pool.map(score, days):
                    rows.extend(result)
            if time.time() - started > protocol['maximum_wall_seconds']:
                raise TimeoutError('Frozen compute limit reached')
        (args.output / 'rows.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
        summary = summarize(rows, protocol)
        if args.limit:
            summary['calibration_passed'] = None
        dump(args.output / 'summary.json', dict(summary, rows=len(rows), wall_seconds=time.time() - started,
             rows_sha256=sha(args.output / 'rows.jsonl'), scope=protocol['claim_scope']))
    except BaseException as error:
        dump(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error), rows=len(rows)))
        raise


if __name__ == '__main__':
    main()
