"""Run one separately registered exploratory catalog sensitivity curve."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy import sparse
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.catalog_calibration import (draw_counts, native_spatial, probability_map,
    randomized_rank, scenario_probabilities, spatial_scores)
from run_catalog_calibration import identity, region, sha, dump


def power_panel(task, config):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(task['seed']).spawn(7)]
    grid, k = region(), config['k']
    probabilities = scenario_probabilities(grid, 'hotspot', config['forecast_hotspot_mass'])
    a = draw_counts(streams[0], k, task['rate'], probabilities)
    b = draw_counts(streams[1], k, task['rate'], probabilities)
    observed_probabilities = scenario_probabilities(grid, 'hotspot', task['observed_hotspot_mass'])
    observation = draw_counts(streams[2], 1, task['rate'], observed_probabilities)
    while observation.sum() == 0:
        observation = draw_counts(streams[2], 1, task['rate'], observed_probabilities)
    native = native_spatial(sparse.vstack([a, b], format='csr'), observation, grid, streams[3])
    density = probability_map(a, config['pseudocount_total_events'])
    score_a, n_a = spatial_scores(a, density)
    score_b, n_b = spatial_scores(b, density)
    score_o, _ = spatial_scores(observation, density)
    return dict(**task, k=k, observed_events=int(observation.sum()), native=native,
                m_a=int((n_a > 0).sum()), m_b=int((n_b > 0).sum()),
                matched_reuse_p=randomized_rank(score_a[n_a > 0], score_o[0], streams[4].random()),
                independent_p=randomized_rank(score_b[n_b > 0], score_o[0], streams[5].random()))


def tasks(config, pilot=False):
    count = config['pilot_panels_per_cell'] if pilot else config['panels_per_cell']
    base = config['engineering_seed_base'] if pilot else config['formal_seed_base']
    result = []
    for i, rate in enumerate(config['rates']):
        for j, mass in enumerate(config['observation_hotspot_masses']):
            for repetition in range(count):
                value = int(np.random.SeedSequence([base, i, j, repetition]).generate_state(1, dtype=np.uint64)[0])
                result.append(dict(rate=rate, observed_hotspot_mass=mass, repetition=repetition, seed=value))
    return result


def chunk(payload):
    batch, config, deadline = payload
    rows = []
    for task in batch:
        if time.time() >= deadline:
            raise TimeoutError('Power-curve deadline reached')
        rows.append(power_panel(task, config))
    use = resource.getrusage(resource.RUSAGE_SELF)
    return dict(rows=rows, pid=__import__('os').getpid(), cpu_seconds=use.ru_utime + use.ru_stime)


def summarize(rows, config):
    cells = []
    for rate in config['rates']:
        for mass in config['observation_hotspot_masses']:
            subset = [r for r in rows if r['rate'] == rate and r['observed_hotspot_mass'] == mass]
            for arm in ['native', 'matched_reuse', 'independent']:
                values = [r['native']['p'] if arm == 'native' else r[arm + '_p'] for r in subset]
                valid = [p for p in values if p is not None]
                n, rejected = len(valid), sum(p < config['alpha'] for p in valid)
                interval = ([float(beta.ppf(.025, rejected, n-rejected+1)) if rejected else 0.,
                             float(beta.ppf(.975, rejected+1, n-rejected)) if rejected < n else 1.] if n else None)
                cells.append(dict(rate=rate, observed_hotspot_mass=mass, arm=arm, total=len(subset),
                    valid=n, invalid=len(subset)-n, rejected=rejected, rejection_rate_valid=rejected/n if n else None,
                    pointwise_descriptive_95_interval=interval,
                    all_panel_rejection_bounds=[rejected/len(subset), (rejected+len(subset)-n)/len(subset)]))
    return cells


def bound(config_path):
    return dict(core=identity(config_path), power_script_sha256=sha(__file__))


def run(args):
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    deadline = min(started + config['maximum_wall_seconds'], datetime.fromisoformat(config['compute_deadline_utc']).timestamp())
    frozen = bound(args.config)
    formal, pilots = tasks(config), tasks(config, True)
    seeds = [t['seed'] for t in formal + pilots]
    if len(seeds) != len(set(seeds)):
        raise ValueError('Power-curve seed collision')
    dump(args.output / 'execution.json', dict(protocol=config, identity=frozen, deadline_epoch=deadline,
         started_utc=datetime.now(timezone.utc).isoformat(), formal_panels=len(formal), pilot_panels=len(pilots)))
    try:
        engineering_started = time.monotonic()
        pilot_rows = chunk((pilots, config, deadline))['rows']
        elapsed = time.monotonic() - engineering_started
        projected = elapsed / len(pilots) * len(formal) / config['workers'] * config['cost_projection_multiplier']
        passed = projected < deadline - time.time()
        dump(args.output / 'qualification.json', dict(passed=passed, pilot_seconds=elapsed,
             projected_formal_seconds=projected, remaining_seconds=deadline-time.time(),
             pilot_panels=len(pilot_rows), pilot_seeds=[t['seed'] for t in pilots]))
        if not passed:
            raise ValueError('Power-curve cost qualification failed')
        rows, cpu = [], {}
        payloads = [(formal[i:i+32], config, deadline) for i in range(0, len(formal), 32)]
        with (args.output / 'panels.jsonl').open('x') as stream:
            with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
                for result in pool.map(chunk, payloads):
                    cpu[result['pid']] = result['cpu_seconds']
                    for row in result['rows']:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    rows.extend(result['rows'])
                    dump(args.output / 'progress.json', dict(completed=len(rows), total=len(formal)))
        if len(rows) != len(formal) or time.time() >= deadline or bound(args.config) != frozen:
            raise ValueError('Power-curve completeness, deadline or identity failed')
        dump(args.output / 'summary.json', dict(cells=summarize(rows, config), total_panels=len(rows),
             wall_seconds=time.time()-started, worker_cpu_seconds=sum(cpu.values()),
             panels_sha256=sha(args.output / 'panels.jsonl'),
             scope='Exploratory complete sensitivity curve; pointwise intervals are descriptive and not simultaneous'))
        dump(args.output / 'completed.json', dict(summary_sha256=sha(args.output / 'summary.json'),
             finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        dump(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args)
