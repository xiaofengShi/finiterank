"""Cross-domain case: Parzen-window typicality checks of a Gaussian-mixture model of handwritten digits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import beta
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wellworld.events.ensemble_audit import vector_ensemble_audit  # noqa: E402

ARMS = ['reuse', 'reuse_pooled', 'independent', 'symmetric']


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def models(config):
    """Fitted mixture, test projections and training scale for every dimension."""
    images = load_digits().data
    order = np.random.default_rng(261101701).permutation(len(images))
    train, test = images[order[:1000]], images[order[1000:]]
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std == 0] = 1
    train, test = (train - mean) / std, (test - mean) / std
    out = {}
    for d in config['dimensions']:
        pca = PCA(n_components=d).fit(train)
        z_train, z_test = pca.transform(train), pca.transform(test)
        gmm = GaussianMixture(10, covariance_type='full', reg_covar=1e-3, random_state=261101702).fit(z_train)
        out[d] = dict(weights=gmm.weights_, means=gmm.means_, chol=np.linalg.cholesky(gmm.covariances_),
                      test=z_test, scale=float(z_train.std(axis=0).mean()))
    return out


def sample(model, n, rng):
    components = rng.choice(len(model['weights']), size=n, p=model['weights'])
    z = rng.standard_normal((n, model['means'].shape[1]))
    return model['means'][components] + np.einsum('nij,nj->ni', model['chol'][components], z)


def tasks(config):
    result = []
    for s, scenario in enumerate(config['scenarios']):
        for d in config['dimensions']:
            for k in config['budgets_k']:
                for repetition in range(config['panels_per_cell']):
                    seed = int(np.random.SeedSequence([config['seed_base'], s, d, k, repetition])
                               .generate_state(1, dtype=np.uint64)[0])
                    result.append(dict(scenario=scenario, d=d, k=k, repetition=repetition, seed=seed))
    return result


def panel(task, model):
    rng = np.random.default_rng(task['seed'])
    k, d = task['k'], task['d']
    a, b = sample(model, k, rng), sample(model, k, rng)
    observed = (sample(model, 1, rng)[0] if task['scenario'] == 'null'
                else model['test'][rng.integers(len(model['test']))])
    bandwidth = model['scale'] * k ** (-1 / (d + 4))
    audit = vector_ensemble_audit(a, b, observed, rng.random(4), bandwidth)
    return dict(scenario=task['scenario'], d=d, k=k, repetition=task['repetition'], seed=task['seed'],
                bandwidth=bandwidth, p={arm: audit[arm]['p'] for arm in ARMS})


def run_chunk(payload):
    chunk, config, deadline = payload
    fitted = models(config)
    rows = []
    for task in chunk:
        if time.time() >= deadline:
            raise TimeoutError('Frozen compute limit reached')
        rows.append(panel(task, fitted[task['d']]))
    return rows


def summarize(rows, config):
    members = 2 * len(config['dimensions']) * len(config['budgets_k'])
    error = (1 - config['calibration_gate']['confidence']) / members
    cells, passed = [], True
    for scenario in config['scenarios']:
        for d in config['dimensions']:
            for k in config['budgets_k']:
                group = [r for r in rows if r['scenario'] == scenario and r['d'] == d and r['k'] == k]
                for arm in ARMS:
                    n, rejected = len(group), sum(r['p'][arm] < config['alpha'] for r in group)
                    interval = [float(beta.ppf(error / 2, rejected, n - rejected + 1)) if rejected else 0.,
                                float(beta.ppf(1 - error / 2, rejected + 1, n - rejected)) if rejected < n else 1.]
                    cells.append(dict(scenario=scenario, d=d, k=k, arm=arm, panels=n, rejected=rejected,
                                      rate=rejected / n, bonferroni_interval=interval))
                    if scenario == 'null' and arm in ['independent', 'symmetric']:
                        passed &= interval[0] <= config['alpha'] <= interval[1]
    return dict(cells=cells, calibration_members=members, calibration_gate_passed=bool(passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', type=int, default=0, help='panels per cell for an engineering run')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    todo = [t for t in tasks(config) if not args.smoke or t['repetition'] < args.smoke]
    if len({t['seed'] for t in todo}) != len(todo):
        raise ValueError('Panel seeds collide')
    dump(args.output / 'execution.json', dict(protocol=config, config_sha256=sha(args.config),
         code_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                      [Path(__file__).resolve(), ROOT / 'src/wellworld/events/ensemble_audit.py']},
         smoke=args.smoke, panels=len(todo), started_utc=datetime.now(timezone.utc).isoformat()))
    deadline = started + config['maximum_wall_seconds']
    rows = []
    try:
        payloads = [(todo[i:i + 100], config, deadline) for i in range(0, len(todo), 100)]
        with ProcessPoolExecutor(config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
            for result in pool.map(run_chunk, payloads):
                rows.extend(result)
        (args.output / 'panels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        summary = summarize(rows, config)
        if args.smoke:
            summary['calibration_gate_passed'] = None
        dump(args.output / 'summary.json', dict(summary, panels=len(rows), wall_seconds=time.time() - started,
             panels_sha256=sha(args.output / 'panels.jsonl'), scope=config['claim_scope']))
    except BaseException as error:
        dump(args.output / 'failure.json', dict(type=type(error).__name__, message=str(error), rows=len(rows)))
        raise


if __name__ == '__main__':
    main()
