"""Pseudocount and resolution sensitivity of the split and symmetric repairs on shared panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.stats import beta

from run_catalog_calibration import dump, region, sha

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import draw_counts, scenario_probabilities  # noqa: E402
from wellworld.events.ensemble_audit import spatial_ensemble_audit  # noqa: E402

REPAIRS = ['independent', 'symmetric']


def scenarios(config):
    return config['null_scenarios'] + config['alternative_scenarios']


def arm_names(config):
    names = [f'{repair}|tau={tau:g}' for tau in config['pseudocounts'] for repair in REPAIRS]
    return names + [f'{repair}|grid={d:g}' for d in config['coarse_resolutions_degrees'] for repair in REPAIRS]


def tasks(config):
    result = []
    for index, scenario in enumerate(scenarios(config)):
        count = config['null_panels_per_cell'] if scenario['kind'] == 'null' else config['alternative_panels_per_cell']
        for k in config['budgets_k']:
            for repetition in range(count):
                seed = int(np.random.SeedSequence([config['seed_base'], index, k, repetition])
                           .generate_state(1, dtype=np.uint64)[0])
                result.append(dict(scenario=scenario, k=k, repetition=repetition, seed=seed))
    return result


def check_seeds(config):
    current = [t['seed'] for t in tasks(config)]
    earlier = set()
    for run in config['prior_seed_runs']:
        for line in (ROOT / 'results/runs' / run / 'panels.jsonl').read_text().splitlines():
            earlier.add(json.loads(line)['seed'])
    if len(current) != len(set(current)) or set(current) & earlier:
        raise ValueError('Seeds collide internally or with prior formal panels')
    return dict(current_seeds=len(current), prior_seeds_checked=len(earlier), disjoint=True)


def block_matrix(config, d):
    """Sparse cells x blocks aggregation matrix for a block size of d degrees."""
    points = np.asarray(region().midpoints())
    lon0, lat0 = config['coarse_origin']
    keys = np.floor((points[:, 0] - lon0) / d).astype(int) * 100000 + np.floor((points[:, 1] - lat0) / d).astype(int)
    _, block = np.unique(keys, return_inverse=True)
    return sparse.csr_matrix((np.ones(len(points)), (np.arange(len(points)), block)),
                             shape=(len(points), block.max() + 1))


def panel(scenario, k, seed, config, blocks):
    grid = region()
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    probabilities = scenario_probabilities(grid, scenario['spatial'])
    a = draw_counts(streams[0], k, scenario['rate'], probabilities)
    b = draw_counts(streams[1], k, scenario['rate'], probabilities)
    obs_probabilities = (scenario_probabilities(grid, 'hotspot', scenario['observed_hotspot_mass'])
                         if scenario['kind'] == 'spatial_shift' else probabilities)
    observation = draw_counts(streams[2], 1, scenario['rate'], obs_probabilities)
    while observation.sum() == 0:
        observation = draw_counts(streams[2], 1, scenario['rate'], obs_probabilities)
    p = {}
    for tau in config['pseudocounts']:
        audit = spatial_ensemble_audit(a, b, observation, streams[3].random(4), tau)
        for repair in REPAIRS:
            p[f'{repair}|tau={tau:g}'] = audit[repair]['p']
    for d in config['coarse_resolutions_degrees']:
        to_block = blocks[d]
        audit = spatial_ensemble_audit((a @ to_block).astype(np.int64), (b @ to_block).astype(np.int64),
                                       (observation @ to_block).astype(np.int64), streams[3].random(4),
                                       config['coarse_pseudocount'])
        for repair in REPAIRS:
            p[f'{repair}|grid={d:g}'] = audit[repair]['p']
    return dict(seed=int(seed), k=int(k), kind=scenario['kind'], observed_events=int(observation.sum()),
                observed_hotspot_events=int(observation[:, probabilities > probabilities.min()].sum())
                if scenario['spatial'] == 'hotspot' else None,
                empty_a=int(np.count_nonzero(np.asarray(a.sum(axis=1)).ravel() == 0)),
                empty_b=int(np.count_nonzero(np.asarray(b.sum(axis=1)).ravel() == 0)), p=p)


def run_chunk(payload):
    chunk, deadline, config = payload
    blocks = {d: block_matrix(config, d) for d in config['coarse_resolutions_degrees']}
    rows = []
    for task in chunk:
        if time.time() >= deadline:
            raise TimeoutError('Frozen compute deadline reached')
        started = time.monotonic()
        value = panel(task['scenario'], task['k'], task['seed'], config, blocks)
        value.update(scenario_id=task['scenario']['id'], repetition=task['repetition'],
                     wall_seconds=time.monotonic() - started)
        rows.append(value)
    return rows


def summarize(rows, config):
    check = config['calibration_check']
    names = arm_names(config)
    members = len(names) * len(config['null_scenarios']) * len(config['budgets_k'])
    error = (1 - check['confidence']) / members
    cells, passed = [], True
    for scenario in scenarios(config):
        for k in config['budgets_k']:
            group = [r for r in rows if r['scenario_id'] == scenario['id'] and r['k'] == k]
            for arm in names:
                valid = [r['p'][arm] for r in group if r['p'][arm] is not None]
                n, rejected = len(valid), sum(v < config['alpha'] for v in valid)
                interval = [float(beta.ppf(error / 2, rejected, n - rejected + 1)) if rejected else 0.,
                            float(beta.ppf(1 - error / 2, rejected + 1, n - rejected)) if rejected < n else 1.]
                cells.append(dict(scenario=scenario['id'], kind=scenario['kind'], k=k, arm=arm, total=len(group),
                                  valid=n, invalid=len(group) - n, rejected=rejected,
                                  rejection_rate_valid=rejected / n if n else None, bonferroni_interval=interval))
                if scenario['kind'] == 'null':
                    passed &= n == len(group) and interval[0] <= config['alpha'] <= interval[1]
    return dict(cells=cells, calibration_members=members, calibration_check_passed=bool(passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', type=int, default=0, help='run this many panels per cell; writes no summary gate')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    deadline = started + config['maximum_wall_seconds']
    todo = tasks(config)
    if args.smoke:
        todo = [t for t in todo if t['repetition'] < args.smoke]
    import csep
    if csep.__version__ != config['pycsep_version']:
        raise ValueError('Run requires the registered pyCSEP version for the region definition')
    frozen = dict(config_sha256=sha(args.config), code_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                  [Path(__file__).resolve(), ROOT / 'src/wellworld/events/ensemble_audit.py',
                   ROOT / 'src/wellworld/events/catalog_calibration.py']})
    dump(args.output / 'execution.json', dict(protocol=config, identity=frozen, seed_check=check_seeds(config),
         smoke=args.smoke, started_utc=datetime.now(timezone.utc).isoformat(), panels=len(todo)))
    # Large panels first so the pool finishes evenly.
    todo.sort(key=lambda t: -t['k'])
    rows = []
    try:
        payloads = [(todo[i:i + 8], deadline, config) for i in range(0, len(todo), 8)]
        with (args.output / 'panels.jsonl').open('x') as stream:
            with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
                for result in pool.map(run_chunk, payloads):
                    for row in result:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    rows.extend(result)
                    dump(args.output / 'progress.json', dict(completed=len(rows), total=len(todo)))
        if len(rows) != len(todo) or time.time() >= deadline:
            raise ValueError('Matrix completeness or deadline failed')
        summary = summarize(rows, config)
        if args.smoke:
            summary['calibration_check_passed'] = None
        dump(args.output / 'summary.json', dict(summary, total_panels=len(rows), wall_seconds=time.time() - started,
             panels_sha256=sha(args.output / 'panels.jsonl'), scope=config['claim_scope']))
    except BaseException as error:
        dump(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error), completed=len(rows)))
        raise


if __name__ == '__main__':
    main()
