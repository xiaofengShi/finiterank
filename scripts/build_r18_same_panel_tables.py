"""Build the consolidated R18 manuscript's same-panel tables and number macros from raw panel records."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/runs/catalog_same_panel_repair_20261030_v1'
CONFIG = ROOT / 'configs/catalog_same_panel_repair_round18_v6.json'
ARMS = ['native', 'native_strict', 'native_midrank', 'reuse_pooled', 'reuse_a', 'independent', 'symmetric']
LABEL = {'null_uniform_2': 'Uniform, $\\lambda=2$', 'null_hotspot_2': 'Hotspot, $\\lambda=2$',
         'null_uniform_20': 'Uniform, $\\lambda=20$', 'null_hotspot_20': 'Hotspot, $\\lambda=20$',
         'shift_hotspot_20': 'Spatial shift, $\\lambda=20$', 'shift_hotspot_2': 'Spatial shift, $\\lambda=2$',
         'count_shift_20_40': 'Count shift $20\\to40$'}


def pct(x, digits=1):
    return f'{100 * x:.{digits}f}'


def load(partial):
    rows = [json.loads(line) for line in (RUN / 'panels.jsonl').read_text().splitlines()]
    summary = None if partial else json.loads((RUN / 'summary.json').read_text())
    return rows, summary


def cells(rows, config):
    out = {}
    for scenario in config['null_scenarios'] + config['alternative_scenarios']:
        for k in config['budgets_k']:
            group = [r for r in rows if r['scenario_id'] == scenario['id'] and r['k'] == k]
            for arm in ARMS:
                valid = [r['p'][arm] for r in group if r['p'][arm] is not None]
                rejected = sum(p < config['alpha'] for p in valid)
                out[scenario['id'], k, arm] = dict(total=len(group), valid=len(valid), invalid=len(group) - len(valid),
                                                    rejected=rejected, rate=rejected / len(valid) if valid else float('nan'))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='draft from an unfinished run; no summary cross-check')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    rows, summary = load(args.partial)
    table = cells(rows, config)
    if summary is not None:
        for cell in summary['cells']:
            mine = table[cell['scenario'], cell['k'], cell['arm']]
            if (mine['valid'], mine['invalid'], mine['rejected']) != (cell['valid'], cell['invalid'], cell['rejected']):
                raise ValueError(f'Raw panels disagree with frozen summary: {cell}')
    (args.output / 'tables').mkdir(parents=True, exist_ok=True)
    budgets = {256: '512', 5000: '10{,}000'}

    lines = ['\\begin{table}[t]', '\\centering\\small',
             '\\caption{Same-panel null experiment: rejection rate (\\%) of a correct forecast among valid results, '
             'nominal 5\\%. Each row is 10{,}000 panels shared by all arms. Native: actual pyCSEP call, with the share of '
             'panels that returned no valid result in parentheses. Strict: native statistic with strict ties. Native and Strict are '
             'as computed in pyCSEP\'s floating point; with ties counted exactly, the two $\\lambda=2$ rows at 512 catalogs give '
             'native 0.0 and 0.0 and strict 91.7 and 42.8 (\\cref{tab:theory}). Reuse: smoothed score '
             'ranked against its own fitting catalogs (pooled $A\\cup B$, or $A$ only with half the budget). Bold: arms in the calibration gate.}',
             '\\label{tab:null}', '\\begin{tabular}{@{}llrrrrrr@{}}', '\\toprule',
             'Null law & Catalogs & Native (invalid) & Strict & Reuse $A\\cup B$ & Reuse $A$ & \\textbf{Split} & \\textbf{Symmetric} \\\\',
             '\\midrule']
    for scenario in config['null_scenarios']:
        for k in config['budgets_k']:
            c = {arm: table[scenario['id'], k, arm] for arm in ARMS}
            native = f"{pct(c['native']['rate'])} ({pct(c['native']['invalid'] / c['native']['total'])})"
            lines.append(f"{LABEL[scenario['id']]} & {budgets[k]} & {native} & {pct(c['native_strict']['rate'])} & "
                         f"{pct(c['reuse_pooled']['rate'])} & {pct(c['reuse_a']['rate'])} & "
                         f"{pct(c['independent']['rate'], 2)} & {pct(c['symmetric']['rate'], 2)} \\\\")
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (args.output / 'tables/same_panel_null.tex').write_text('\n'.join(lines) + '\n')

    paired = {(c['scenario'], c['k']): c for c in (summary or {}).get('paired_power', [])}
    lines = ['\\begin{table}[t]', '\\centering\\small',
             '\\caption{Same-panel alternatives: rejection rate (\\%) among valid results, 2{,}000 paired panels per row. '
             '$\\Delta$: symmetric minus split, in points; Holm-adjusted exact McNemar $p$ over the six split-versus-symmetric comparisons. '
             'The native test is shown for reference; it is not calibrated (\\cref{tab:null}). Spatial scores are not designed to detect the count shift.}',
             '\\label{tab:power}', '\\begin{tabular}{@{}llrrrrr@{}}', '\\toprule',
             'Alternative & Catalogs & Native & Split & Symmetric & $\\Delta$ & Holm $p$ \\\\', '\\midrule']
    for scenario in config['alternative_scenarios']:
        for k in config['budgets_k']:
            c = {arm: table[scenario['id'], k, arm] for arm in ARMS}
            comparison = paired.get((scenario['id'], k))
            holm = '--' if comparison is None else (f"{comparison['holm_p']:.1e}" if comparison['holm_p'] < .001
                                                    else f"{comparison['holm_p']:.3f}")
            delta = 100 * (c['symmetric']['rate'] - c['independent']['rate'])
            lines.append(f"{LABEL[scenario['id']]} & {budgets[k]} & {pct(c['native']['rate'])} & "
                         f"{pct(c['independent']['rate'])} & {pct(c['symmetric']['rate'])} & {delta:+.1f} & {holm} \\\\")
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (args.output / 'tables/same_panel_power.tex').write_text('\n'.join(lines) + '\n')

    lines = ['\\begin{table}[h]', '\\centering\\small',
             '\\caption{Native tie variants and invalid counts in the same-panel experiment (rejections / valid), as computed '
             'in pyCSEP\'s floating point. \\Cref{tab:theory} gives exact recounts of the two $\\lambda=2$ null rows at 512 catalogs.}',
             '\\label{tab:midrank}', '\\begin{tabular}{@{}llrrrr@{}}', '\\toprule',
             'Scenario & Catalogs & Invalid & Native ($\\le$) & Mid-rank & Strict ($<$) \\\\', '\\midrule']
    for scenario in config['null_scenarios'] + config['alternative_scenarios']:
        for k in config['budgets_k']:
            c = {arm: table[scenario['id'], k, arm] for arm in ARMS}
            lines.append(f"{LABEL[scenario['id']]} & {budgets[k]} & {c['native']['invalid']} & "
                         + ' & '.join(f"{c[a]['rejected']}/{c[a]['valid']}" for a in ['native', 'native_midrank', 'native_strict'])
                         + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (args.output / 'tables/same_panel_midrank.tex').write_text('\n'.join(lines) + '\n')

    nulls = [s['id'] for s in config['null_scenarios']]
    repair = [table[s, k, a]['rate'] for s in nulls for k in config['budgets_k'] for a in ['independent', 'symmetric']]
    native = [table[s, k, 'native']['rate'] for s in nulls for k in config['budgets_k']]
    native_seconds = {k: np.mean([r['native_seconds'] for r in rows if r['k'] == k]) for k in config['budgets_k']}
    repair_seconds = {k: np.mean([r['repair_seconds'] for r in rows if r['k'] == k]) for k in config['budgets_k']}
    macros = {
        'TotalPanels': f"{len(rows):,}".replace(',', '{,}'),
        'GateCells': str(2 * len(nulls) * len(config['budgets_k'])),
        'GateRange': f"{pct(min(repair), 2)}--{pct(max(repair), 2)}\\%",
        'NativeNullRange': f"{pct(min(native))}--{pct(max(native))}\\%",
        'NativeSecondsLarge': f"{native_seconds[5000]:.2f}", 'RepairSecondsLarge': f"{repair_seconds[5000]:.2f}",
        'NativeSecondsSmall': f"{native_seconds[256]:.3f}", 'RepairSecondsSmall': f"{repair_seconds[256]:.3f}",
        'GatePassed': 'passed' if summary and summary['calibration_gate_passed'] else 'PENDING',
    }
    if summary is not None:
        # The summary was written post hoc, so wall time runs from the frozen start to the last panel write.
        from datetime import datetime
        started = datetime.fromisoformat(json.loads((RUN / 'execution.json').read_text())['started_utc']).timestamp()
        macros['RunWallHours'] = f"{((RUN / 'panels.jsonl').stat().st_mtime - started) / 3600:.2f}"
        macros['RunPanelCpuHours'] = f"{sum(r['wall_seconds'] for r in rows) / 3600:.1f}"
    (args.output / 'numbers.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items()))
    print(json.dumps(macros, indent=1))
    print(json.dumps({f'{s}|{k}|{a}': round(v['rate'], 4) for (s, k, a), v in table.items()}, indent=0))


if __name__ == '__main__':
    main()
