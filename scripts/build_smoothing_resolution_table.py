"""Build the pseudocount and resolution sensitivity table from the frozen run summary."""
import argparse
import json
from pathlib import Path


def rate(cells, scenario, k, arm):
    cell = next(c for c in cells if c['scenario'] == scenario and c['k'] == k and c['arm'] == arm)
    return 100 * cell['rejection_rate_valid']


def build(summary):
    if not summary['calibration_check_passed']:
        raise ValueError('Calibration check failed; the sensitivity table is not interpretable')
    cells = summary['cells']
    arms = list(dict.fromkeys(c['arm'] for c in cells))
    nulls = sorted({c['scenario'] for c in cells if c['kind'] == 'null'})
    lines = [r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{Sensitivity of the repairs to the pseudocount $\tau$ and to the grid resolution, '
             r'on 40{,}000 shared panels of a protocol frozen before generation (fresh seeds). '
             r'Null: range of rejection rates (\%) over the eight null cells (4{,}000 panels each); '
             r'every one of the 128 Bonferroni intervals contains 5\% and no result is invalid. '
             r'Power: rejection rate (\%) for the hotspot-mass shift $0.8\to0.4$, 2{,}000 panels per cell. '
             r'Coarse grids aggregate the $0.1^\circ$ RELM cells into $d$-degree blocks with $\tau=1$; '
             r'the published repairs are the $\tau=1$, $0.1^\circ$ rows.}',
             r'\label{tab:sensitivity}', r'\begin{tabular}{@{}llrrrrr@{}}', r'\toprule',
             r' & & & \multicolumn{2}{c}{Shift, $\lambda=20$} & \multicolumn{2}{c}{Shift, $\lambda=2$} \\',
             r'\cmidrule(lr){4-5}\cmidrule(l){6-7}',
             r'Repair & Setting & Null range & 512 & 10{,}000 & 512 & 10{,}000 \\', r'\midrule']
    for index, arm in enumerate(arms):
        repair, setting = arm.split('|')
        name, value = setting.split('=')
        label = rf'$\tau={value}$' if name == 'tau' else rf'${value}^\circ$ grid'
        if index and name == 'grid' and arms[index - 1].split('|')[1].startswith('tau'):
            lines.append(r'\midrule')
        null = [rate(cells, s, k, arm) for s in nulls for k in (256, 5000)]
        power = [rate(cells, s, k, arm) for s in ('shift_hotspot_20', 'shift_hotspot_2') for k in (256, 5000)]
        lines.append(f'{"Split" if repair == "independent" else "Symmetric"} & {label} & '
                     f'{min(null):.1f}--{max(null):.1f} & ' + ' & '.join(f'{p:.1f}' for p in power) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(build(json.loads(args.summary.read_text())))
