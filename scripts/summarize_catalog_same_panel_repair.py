"""Summarise the completed same-panel run after its in-run summary step failed.

The formal runner wrote all panels and then raised KeyError('lower') because it looked up gate
bounds under keys that the frozen config states only in its 'pass_if' text. This script leaves the
runner's failure.json in place, checks that panels.jsonl holds exactly the frozen task matrix,
reads the bounds [0.035, 0.065] from the frozen config text, and applies the runner's own
summarize() with those bounds.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_catalog_same_panel_repair as runner  # noqa: E402
from run_catalog_calibration import dump, sha  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    execution = json.loads((args.input / 'execution.json').read_text())
    failure = json.loads((args.input / 'failure.json').read_text())
    if execution['protocol'] != config or failure != dict(type='KeyError', message="'lower'", completed=92000):
        raise ValueError('Unexpected protocol or failure record')
    rows = [json.loads(line) for line in (args.input / 'panels.jsonl').read_text().splitlines()]
    expected = {(t['scenario']['id'], t['k'], t['repetition'], t['seed']) for t in runner.tasks(config)}
    found = {(r['scenario_id'], r['k'], r['repetition'], r['seed']) for r in rows}
    if len(rows) != len(expected) or found != expected:
        raise ValueError('Panels do not match the frozen task matrix')
    bounds = [float(x) for x in re.search(r'\[([\d.]+), ([\d.]+)\]', config['calibration_gate']['pass_if']).groups()]
    gate = dict(config['calibration_gate'], lower=bounds[0], upper=bounds[1])
    rows.sort(key=lambda r: (r['scenario_id'], r['k'], r['repetition']))
    summary = runner.summarize(rows, dict(config, calibration_gate=gate))
    last_write = (args.input / 'panels.jsonl').stat().st_mtime
    dump(args.input / 'summary.json', dict(summary, total_panels=len(rows),
         panels_sha256=sha(args.input / 'panels.jsonl'), gate_bounds_from_config_text=bounds,
         panels_finished_before_deadline=last_write < execution['deadline_epoch'],
         summarised_by=dict(script='scripts/summarize_catalog_same_panel_repair.py', script_sha256=sha(__file__),
                            reason='in-run summary raised KeyError lower; failure.json retained'),
         native_reimplementation_identical=len(rows), scope=config['claim_scope']))
    dump(args.input / 'completed.json', dict(summary_sha256=sha(args.input / 'summary.json'),
         execution_sha256=sha(args.input / 'execution.json'), failure_sha256=sha(args.input / 'failure.json'),
         finished_utc=datetime.now(timezone.utc).isoformat(), note='summary written post hoc from complete panels'))
    print(json.dumps(dict(gate_passed=summary['calibration_gate_passed'], panels=len(rows),
                          before_deadline=last_write < execution['deadline_epoch']), indent=1))


if __name__ == '__main__':
    main()
