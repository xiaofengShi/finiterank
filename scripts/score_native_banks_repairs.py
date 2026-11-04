"""Add the symmetric and pooled-reuse arms to the fixed-model ETAS/SMASH bank diagnostic.

Each nonempty C-bank catalog is treated as a pseudo-observation from the same fitted model,
conditional on the realised A/B banks (as in the original native scoring). Native results
are read from the frozen scoring run; this script only adds arms.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from wellworld.events.ensemble_audit import spatial_ensemble_audit  # noqa: E402

KS = [64, 256, 1024]
SCORING = {'etas': ROOT / 'results/runs/native_etas_scoring_20261027_v1',
           'smash': ROOT / 'results/runs/native_smash_scoring_20261027_v1'}
SEED = 261030003


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_matrix(model):
    wanted = json.loads((SCORING[model] / 'execution.json').read_text())['identity']['matrix_complete_sha256']
    for folder in sorted(list((ROOT / 'results/runs').iterdir()) + list((ROOT / 'results/runs').glob('*/matrix'))):
        receipt = folder / 'completed.json'
        if folder.is_dir() and receipt.exists() and sha(receipt) == wanted and (folder / 'C').is_dir():
            return folder
    raise ValueError(f'No matrix matches the frozen {model} scoring receipt')


def load_counts(model):
    from csep.core import regions
    from evaluate_native_catalogs import load_bank
    region = regions.create_space_magnitude_region(regions.california_relm_region(), regions.magnitude_bins(2.5, 7.65, .1))
    matrix = find_matrix(model)
    counts = {name: load_bank(matrix / name, 1024, region)[1] for name in ['A', 'B', 'C']}
    return matrix, counts


def score(payload):
    model, k = payload
    _, counts = load_counts(model)
    a, b, c = counts['A'][:k], counts['B'][:k], counts['C']
    sizes = np.asarray(c.sum(axis=1)).ravel()
    rows = []
    for index in np.flatnonzero(sizes > 0):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 0 if model == 'etas' else 1, k, int(index)]))
        audit = spatial_ensemble_audit(a, b, c[index], rng.random(4))
        rows.append(dict(model=model, k=k, catalog_id=int(index),
                         **{arm: audit[arm]['p'] for arm in ['reuse', 'reuse_pooled', 'independent', 'symmetric']}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [(m, k) for m in ['etas', 'smash'] for k in KS]
    with ProcessPoolExecutor(len(tasks)) as pool:
        rows = [r for result in pool.map(score, tasks) for r in result]
    native = {}
    for model in ['etas', 'smash']:
        for d in json.loads((SCORING[model] / 'conditional_diagnostics.json').read_text()):
            native[model, d['k'], d['catalog_id']] = d
    summary = []
    for model, k in tasks:
        group = [r for r in rows if r['model'] == model and r['k'] == k]
        cell = dict(model=model, k=k, applicable=len(group))
        for arm in ['reuse', 'reuse_pooled', 'independent', 'symmetric']:
            ps = [r[arm] for r in group if r[arm] is not None]
            cell[arm] = dict(valid=len(ps), rejected=int(sum(p < .05 for p in ps)))
        nat = [native[model, k, r['catalog_id']] for r in group]
        valid = [d['native_p'] for d in nat if d['native_p'] is not None]
        cell['native'] = dict(valid=len(valid), invalid=len(nat) - len(valid), rejected=int(sum(p < .05 for p in valid)))
        cell['frozen_independent_rejected'] = int(sum(d['independent_p'] < .05 for d in nat))
        summary.append(cell)
    (args.output / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (args.output / 'summary.json').write_text(json.dumps(dict(
        cells=summary, seed_root=SEED, script_sha256=sha(__file__),
        matrices={m: str(find_matrix(m).relative_to(ROOT)) for m in ['etas', 'smash']},
        scope='conditional on realised A/B banks of one fixed day; pseudo-observations share A/B; not independent panels'), indent=1) + '\n')
    for cell in summary:
        print(json.dumps(cell))


if __name__ == '__main__':
    main()
