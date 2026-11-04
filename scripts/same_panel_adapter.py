"""Run the frozen same-panel runner with a separately recorded runtime budget.

`scripts/run_catalog_same_panel_repair.py` and `configs/catalog_same_panel_repair_round18_v6.json`
are executed with their bytes unchanged (both hashes are pinned below and checked before
anything runs). This adapter injects only what a fresh run cannot obtain from the frozen files,
and records each injection in `adapter_receipt.json` beside the runner's own outputs:

1. Runtime budget. The frozen `formal_compute_deadline_utc` (2026-10-31T16:18:03Z) has expired, so
   the frozen runner refuses to start. The budget file replaces it with a deadline relative to
   the start of qualification; only the runtime fields in BUDGET_FIELDS may change. The scientific
   protocol (scenarios, budgets K, seeds, arms, alpha, gate) is untouched.
2. Prior seeds. The runner's `check_seeds` reads three unbundled `panels.jsonl` files. The adapter
   reads the packed record from `scripts/build_prior_seed_set.py` instead: it regenerates the
   prior seeds from their frozen enumerators and refuses unless the digest equals the one taken
   from the panel files.
3. Gate bounds. The frozen config states the calibration-gate bounds only inside its `pass_if`
   text, while the runner's in-run summary reads the keys `lower`/`upper`; the 2026-10-30 run raised
   KeyError('lower') after all 92,000 panels. The bounds are parsed from that text exactly as
   `summarize_catalog_same_panel_repair.py` does, and added as the two missing keys.

Modes: `preflight` (no pyCSEP needed: hashes, budget, seed check, gate bounds, native environment
report), `qualify` and `run` (the frozen runner's own modes; they need pyCSEP 0.6.3).
"""
import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

FROZEN = {'scripts/run_catalog_same_panel_repair.py': '3a9e33bc541103c7b8f28c42da6396b55de376288dec433543d366ed002f3bbc',
          'configs/catalog_same_panel_repair_round18_v6.json': '7fb99d061d7cc64c5956226f3468cf7ac426f9f8242508cbbc62c6ea07fba6af'}
RUNNER, CONFIG = FROZEN
BUDGET_FIELDS = {'formal_compute_deadline_utc', 'maximum_formal_wall_seconds', 'workers',
                 'qualification_workers', 'maximum_qualification_wall_seconds'}
DEFAULT_BUDGET = ROOT / 'configs/catalog_same_panel_repair_runtime_budget_20261103_v1.json'
RECEIPT = 'adapter_receipt.json'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def seed_digest(seeds):
    return hashlib.sha256(np.array(sorted(set(seeds)), dtype='>u8').tobytes()).hexdigest()


def check_frozen():
    found = {path: sha(ROOT / path) for path in FROZEN}
    changed = [path for path in FROZEN if found[path] != FROZEN[path]]
    if changed:
        raise ValueError(f'Frozen same-panel files changed: {changed}')
    return found


def regenerate(script, config):
    """Formal seeds of an earlier runner, from its own frozen enumerator and config."""
    module = importlib.import_module(Path(script).stem)
    return [int(t['seed']) for t in module.tasks(json.loads((ROOT / config).read_text()))]


def prior_seeds(record_path):
    record = json.loads(Path(record_path).read_text())
    import run_catalog_same_panel_repair as runner
    if sorted(r['run'] for r in record['runs']) != sorted(runner.PRIOR_RUNS):
        raise ValueError('Seed record does not cover exactly the frozen PRIOR_RUNS')
    union, runs = set(), []
    for entry in record['runs']:
        recipe = entry['recipe']
        script = recipe['enumerator'].split(':')[0]
        seeds = regenerate(script, recipe['config'])
        if len(seeds) != entry['unique_seeds'] or seed_digest(seeds) != entry['seed_set_sha256']:
            raise ValueError(f'{entry["run"]}: regenerated seeds differ from those extracted from panels.jsonl')
        union |= set(seeds)
        # The digest is the binding check; script bytes may differ after anonymisation of paths.
        runs.append(dict(run=entry['run'], seeds=len(seeds), digest_matches_extraction=True,
                         config_sha256_matches=sha(ROOT / recipe['config']) == recipe['config_sha256'],
                         enumerator_sha256_matches=sha(ROOT / script) == recipe['script_sha256']))
    if len(union) != record['union']['seeds'] or seed_digest(union) != record['union']['seed_set_sha256']:
        raise ValueError('Union of prior seeds differs from the record')
    return union, dict(record=rel(record_path), record_sha256=sha(record_path), runs=runs)


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def make_check_seeds(record_path):
    def check_seeds(config):
        import run_catalog_same_panel_repair as runner
        current = [t['seed'] for t in runner.tasks(config) + runner.tasks(config, True)]
        earlier, provenance = prior_seeds(record_path)
        if len(current) != len(set(current)) or set(current) & earlier:
            raise ValueError('Same-panel seeds collide internally or with prior formal panels')
        return dict(current_formal_and_pilot_seeds=len(current), prior_formal_seeds_checked=len(earlier),
                    disjoint=True, prior_seed_source=provenance)
    return check_seeds


def gate_bounds(config):
    """The bounds as summarize_catalog_same_panel_repair.py reads them from the frozen text."""
    match = re.search(r'\[([\d.]+), ([\d.]+)\]', config['calibration_gate']['pass_if'])
    return [float(x) for x in match.groups()]


def effective_config(frozen, budget, deadline_utc, cli):
    overrides = dict(budget.get('overrides', {}), **{k: v for k, v in cli.items() if v is not None})
    unknown = set(overrides) - BUDGET_FIELDS
    if unknown:
        raise ValueError(f'Only runtime fields may be overridden, not {sorted(unknown)}')
    config = copy.deepcopy(frozen)
    changes = []
    for key, value in dict(overrides, formal_compute_deadline_utc=deadline_utc).items():
        if config.get(key) != value:
            changes.append(dict(field=key, frozen=frozen.get(key), injected=value))
            config[key] = value
    lower, upper = gate_bounds(frozen)
    if {'lower', 'upper'} & set(frozen['calibration_gate']):
        raise ValueError('Frozen gate unexpectedly carries explicit bounds')
    config['calibration_gate'] = dict(frozen['calibration_gate'], lower=lower, upper=upper)
    changes.append(dict(field='calibration_gate.lower/upper', frozen='only in pass_if text',
                        injected=[lower, upper]))
    return config, changes


def native_environment():
    try:
        version = importlib.metadata.version('pycsep')
    except importlib.metadata.PackageNotFoundError:
        version = None
    return dict(pycsep=version, required='0.6.3', ready=version == '0.6.3')


def load_budget(path):
    budget = json.loads(Path(path).read_text())
    if budget['applies_to'] != {path_: digest for path_, digest in FROZEN.items()}:
        raise ValueError('Budget file is bound to other frozen files')
    return budget


def receipt(args, budget, frozen_hashes, config, changes, deadline_epoch, started, seed_receipt=None):
    return dict(adapter=dict(script='scripts/same_panel_adapter.py', script_sha256=sha(__file__)),
                mode=args.mode, frozen_files=frozen_hashes, frozen_bytes_unchanged=True,
                budget=dict(file=rel(args.budget), sha256=sha(args.budget),
                            budget_id=budget['budget_id']),
                cli_overrides=dict(workers=args.workers, deadline_seconds=args.deadline_seconds),
                injected=changes, effective_config_sha256=canonical_sha(config),
                deadline_epoch=deadline_epoch,
                deadline_utc=datetime.fromtimestamp(deadline_epoch, timezone.utc).isoformat(),
                adapter_started_utc=datetime.fromtimestamp(started, timezone.utc).isoformat(),
                seed_record=dict(file=rel(args.seed_record), sha256=sha(args.seed_record)),
                seed_check=seed_receipt, native_environment=native_environment(), python=sys.version.split()[0],
                note='Runtime budget is new accounting; it is not the frozen 2026-10-29 budget and the '
                     'frozen protocol fields other than BUDGET_FIELDS are unchanged')


def write_receipt(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['preflight', 'qualify', 'run'])
    parser.add_argument('--config', type=Path, default=ROOT / CONFIG)
    parser.add_argument('--budget', type=Path, default=DEFAULT_BUDGET)
    parser.add_argument('--seed-record', type=Path)
    parser.add_argument('--qualification', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, help='runtime override of the frozen 48 formal workers (recorded)')
    parser.add_argument('--deadline-seconds', type=float,
                        help='seconds from the start of qualification to the formal deadline (recorded)')
    args = parser.parse_args(argv)
    started = time.time()
    if args.config.resolve() != (ROOT / CONFIG).resolve():
        raise ValueError(f'The adapter runs only the frozen {CONFIG}')
    frozen_hashes = check_frozen()
    budget = load_budget(args.budget)
    args.seed_record = args.seed_record or ROOT / budget['seed_record']
    if sha(args.seed_record) != budget['seed_record_sha256']:
        raise ValueError('Seed record differs from the one bound in the budget file')
    frozen = json.loads(args.config.read_text())
    import run_catalog_same_panel_repair as runner
    check_seeds = make_check_seeds(args.seed_record)

    if args.mode == 'run':
        if args.qualification is None:
            raise ValueError('run needs --qualification')
        earlier = json.loads((args.qualification / RECEIPT).read_text())
        if (earlier['mode'] != 'qualify' or earlier.get('outcome') != 'passed' or earlier['frozen_files'] != frozen_hashes
                or earlier['budget']['sha256'] != sha(args.budget) or earlier['seed_record']['sha256'] != sha(args.seed_record)):
            raise ValueError('Qualification was produced under another adapter budget or frozen identity')
        if args.workers is not None or args.deadline_seconds is not None:
            raise ValueError('run inherits workers and deadline from its qualification receipt')
        args.workers, args.deadline_seconds = (earlier['cli_overrides']['workers'],
                                               earlier['cli_overrides']['deadline_seconds'])
        deadline_epoch = earlier['deadline_epoch']
    else:
        seconds = args.deadline_seconds if args.deadline_seconds is not None else budget['deadline']['seconds_after_qualification_start']
        deadline_epoch = started + seconds
    deadline_utc = datetime.fromtimestamp(deadline_epoch, timezone.utc).isoformat()
    config, changes = effective_config(frozen, budget, deadline_utc, dict(workers=args.workers))
    if args.mode == 'run' and canonical_sha(config) != earlier['effective_config_sha256']:
        raise ValueError('Effective config differs from the qualified one')

    if args.mode == 'preflight':
        seed_receipt = check_seeds(config)
        args.output.mkdir(parents=True, exist_ok=False)
        value = receipt(args, budget, frozen_hashes, config, changes, deadline_epoch, started, seed_receipt)
        value.update(gate_bounds=gate_bounds(frozen), formal_panels=len(runner.tasks(config)),
                     pilot_panels=len(runner.tasks(config, True)),
                     ready_for_qualify=value['native_environment']['ready'])
        write_receipt(args.output / RECEIPT, value)
        print(json.dumps({k: value[k] for k in ['frozen_bytes_unchanged', 'deadline_utc', 'seed_check',
                                                'gate_bounds', 'native_environment', 'ready_for_qualify']}, indent=1))
        return value

    if args.output.exists():
        raise FileExistsError(args.output)
    runner_args = argparse.Namespace(config=args.config, qualification=args.qualification, output=args.output)
    original_check = runner.check_seeds
    runner.check_seeds = check_seeds  # the frozen qualify() looks the check up as a module global
    try:
        (runner.qualify if args.mode == 'qualify' else runner.run)(runner_args, config)
    finally:
        runner.check_seeds = original_check
        if args.output.is_dir() and not (args.output / RECEIPT).exists():
            seed_check, passed = None, False
            if args.mode == 'qualify' and (args.output / 'qualification.json').exists():
                qualification = json.loads((args.output / 'qualification.json').read_text())
                seed_check, passed = qualification['seed_check'], qualification['passed']
            elif args.mode == 'run':
                passed = (args.output / 'completed.json').exists()
            value = receipt(args, budget, frozen_hashes, config, changes, deadline_epoch, started, seed_check)
            value['frozen_bytes_unchanged'] = {p: sha(ROOT / p) for p in FROZEN} == FROZEN
            value['outcome'] = 'passed' if passed else 'failed'
            write_receipt(args.output / RECEIPT, value)


if __name__ == '__main__':
    main()
