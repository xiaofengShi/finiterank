"""Extract the formal seeds of the three PRIOR_RUNS of the same-panel runner into a small, packable record.

`run_catalog_same_panel_repair.check_seeds` needs only the set of seeds already used by the
earlier formal panels, not the panels themselves. The 46,000 seeds are uniform 64-bit integers,
so an explicit list cannot be compressed below about 370 KB. This record therefore stores, per
run, the SHA-256 of the extracted seed set together with the frozen enumerator and config that
generated it, after checking here that the enumerator reproduces exactly the extracted set.
A reader without the panel files regenerates the seeds from the recipe and checks the digest
(`same_panel_adapter.prior_seeds`).

Digest rule: SHA-256 of the sorted unique seeds written as big-endian unsigned 64-bit integers.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECIPES = {
    'catalog_calibration_formal_20261027_v2': ('scripts/run_catalog_calibration.py', 'configs/csep_calibration_round18_v1.json'),
    'catalog_10000_budget_20261027_v2': ('scripts/run_catalog_10000_budget_v2.py', 'configs/catalog_10000_budget_round18_v2.json'),
    'catalog_power_curve_20261027_v1': ('scripts/run_catalog_power_curve.py', 'configs/catalog_power_curve_round18_v1.json'),
}
DIGEST_RULE = 'sha256 of sorted unique seeds as big-endian uint64'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def seed_digest(seeds):
    return hashlib.sha256(np.array(sorted(set(seeds)), dtype='>u8').tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'results/runs')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(ROOT / 'scripts'))
    sys.path.insert(0, str(ROOT / 'src'))
    from same_panel_adapter import regenerate  # noqa: E402
    import run_catalog_same_panel_repair as runner  # noqa: E402
    if sorted(RECIPES) != sorted(runner.PRIOR_RUNS):
        raise ValueError('Recipes must cover exactly the frozen PRIOR_RUNS')
    runs, union = [], set()
    for run in runner.PRIOR_RUNS:
        script, config = RECIPES[run]
        panels = args.runs / run / 'panels.jsonl'
        rows = [json.loads(line)['seed'] for line in panels.read_text().splitlines()]
        execution = json.loads((args.runs / run / 'execution.json').read_text())
        if execution['protocol'] != json.loads((ROOT / config).read_text()):
            raise ValueError(f'{run}: execution protocol differs from {config}')
        regenerated = regenerate(script, config)
        if len(rows) != len(set(rows)) or set(rows) != set(regenerated) or len(regenerated) != len(set(regenerated)):
            raise ValueError(f'{run}: enumerator does not reproduce the extracted seeds')
        union |= set(rows)
        runs.append(dict(run=run, panels_jsonl_sha256=sha(panels), panels_jsonl_bytes=panels.stat().st_size,
                         rows=len(rows), unique_seeds=len(set(rows)), seed_set_sha256=seed_digest(rows),
                         recipe=dict(enumerator=f'{script}:tasks', script_sha256=sha(ROOT / script),
                                     config=config, config_sha256=sha(ROOT / config),
                                     execution_protocol_equals_config=True)))
    record = dict(purpose='Seeds already used by the formal panels of the same-panel runner PRIOR_RUNS; '
                          'replaces reading their panels.jsonl in the seed-collision check',
                  created_utc=datetime.now(timezone.utc).isoformat(), digest_rule=DIGEST_RULE,
                  extraction="field 'seed' of every line of results/runs/<run>/panels.jsonl",
                  builder=dict(script='scripts/build_prior_seed_set.py', script_sha256=sha(__file__)),
                  runs=runs, union=dict(seeds=len(union), seed_set_sha256=seed_digest(union)),
                  scope='seed-collision bookkeeping only; carries no panel result')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(record, indent=1) + '\n')
    print(f'{len(union)} prior seeds from {len(runs)} runs -> {args.output} ({args.output.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
