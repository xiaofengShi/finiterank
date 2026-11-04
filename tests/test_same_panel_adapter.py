"""Adapter that re-runs the frozen same-panel runner under a separately recorded budget (no pyCSEP needed)."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import same_panel_adapter as adapter  # noqa: E402

FROZEN_CONFIG = json.loads((ROOT / adapter.CONFIG).read_text())
BUDGET = json.loads(adapter.DEFAULT_BUDGET.read_text())


def test_frozen_files_keep_their_pinned_bytes():
    assert adapter.check_frozen() == adapter.FROZEN
    assert BUDGET['applies_to'] == adapter.FROZEN


def test_frozen_deadline_has_expired_so_injection_is_needed():
    from datetime import datetime, timezone
    assert datetime.fromisoformat(FROZEN_CONFIG['formal_compute_deadline_utc']) < datetime.now(timezone.utc)


def test_only_runtime_fields_change():
    config, changes = adapter.effective_config(FROZEN_CONFIG, BUDGET, '2030-01-01T00:00:00+00:00', dict(workers=8))
    changed = {c['field'] for c in changes}
    assert changed == {'formal_compute_deadline_utc', 'workers', 'calibration_gate.lower/upper'}
    assert config['calibration_gate']['lower'] == 0.035 and config['calibration_gate']['upper'] == 0.065
    for key in set(FROZEN_CONFIG) - {'formal_compute_deadline_utc', 'workers', 'calibration_gate'}:
        assert config[key] == FROZEN_CONFIG[key]
    assert {k: v for k, v in config['calibration_gate'].items() if k not in ('lower', 'upper')} == FROZEN_CONFIG['calibration_gate']
    assert json.loads((ROOT / adapter.CONFIG).read_text()) == FROZEN_CONFIG


@pytest.mark.parametrize('field', ['alpha', 'budgets_k', 'formal_seed_base', 'null_panels_per_cell'])
def test_scientific_fields_cannot_be_overridden(field):
    with pytest.raises(ValueError, match='runtime fields'):
        adapter.effective_config(FROZEN_CONFIG, dict(BUDGET, overrides={field: 1}), '2030-01-01T00:00:00+00:00', {})


def test_seed_record_regenerates_the_extracted_prior_seeds():
    record = ROOT / BUDGET['seed_record']
    assert adapter.sha(record) == BUDGET['seed_record_sha256'] and record.stat().st_size < 8192
    seeds, provenance = adapter.prior_seeds(record)
    assert len(seeds) == 46000 and all(r['digest_matches_extraction'] for r in provenance['runs'])


def test_tampered_seed_record_is_refused(tmp_path):
    record = json.loads((ROOT / BUDGET['seed_record']).read_text())
    record['runs'][0]['seed_set_sha256'] = '0' * 64
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='regenerated seeds differ'):
        adapter.prior_seeds(path)


def test_preflight_passes_seed_check_and_injects_a_live_deadline(tmp_path):
    value = adapter.main(['preflight', '--output', str(tmp_path / 'preflight')])
    assert value['frozen_bytes_unchanged'] and value['seed_check']['disjoint']
    assert value['seed_check']['current_formal_and_pilot_seeds'] == 92016
    assert value['seed_check']['prior_formal_seeds_checked'] == 46000
    assert value['gate_bounds'] == [0.035, 0.065] and value['formal_panels'] == 92000
    assert value['deadline_utc'] > FROZEN_CONFIG['formal_compute_deadline_utc']
    assert (tmp_path / 'preflight' / adapter.RECEIPT).is_file()
    assert adapter.check_frozen() == adapter.FROZEN


def test_adapter_matches_the_original_check_when_panels_exist():
    runs = [r['run'] for r in json.loads((ROOT / BUDGET['seed_record']).read_text())['runs']]
    if not all((ROOT / 'results/runs' / run / 'panels.jsonl').is_file() for run in runs):
        pytest.skip('prior panel records are not bundled')
    import run_catalog_same_panel_repair as runner
    original = runner.check_seeds(FROZEN_CONFIG)
    replaced = adapter.make_check_seeds(ROOT / BUDGET['seed_record'])(FROZEN_CONFIG)
    assert {k: replaced[k] for k in original} == original
