"""Build the known-wrong-forecast power table from the frozen v1 and v2 audit summaries."""
import argparse
import json
from pathlib import Path

ARMS = ['native', 'independent', 'symmetric', 'symmetric_grid_0.5']
LABELS = {'etas': 'ETAS (correct)', 'shift_0.2': r'Shifted $0.2^\circ$', 'shift_0.5': r'Shifted $0.5^\circ$',
          'sharpen_0.5': 'Over-sharp', 'box_0.2': r'Scattered $0.2^\circ$', 'box_0.5': r'Scattered $0.5^\circ$',
          'uniform': 'Uniform'}


def per_applicable(cell, arm):
    """Rejections per applicable test, so that an undefined native result counts as no rejection."""
    return 100 * cell[arm]['rejected'] / cell['applicable']


def build(v1, v2):
    if not (v1['calibration_passed'] and v2['calibration_passed']):
        raise ValueError('An audit failed its calibration check; the table is not interpretable')
    lines = [r'\begin{table}[t]', r'\centering\footnotesize', r'\setlength{\tabcolsep}{3pt}',
             r'\caption{Known-wrong forecasts on clustered catalogs: each day'"'"r's ETAS banks are perturbed and '
             r'scored against that day'"'"r's ten unchanged correct-model ETAS pseudo-observations (6{,}570 '
             r'applicable tests in California, 5{,}794 in Italy). Entries are rejections per applicable test (\%), '
             r'so an undefined native result counts as no rejection; native invalid share in parentheses. '
             r'Top: protocol v2 (displaced, too concentrated). Bottom: protocol v1 (too diffuse), which no '
             r'likelihood-based spatial statistic can detect. ETAS rows: the correct forecast.}',
             r'\label{tab:wrong}', r'\begin{tabular}{@{}lrrrrrrrr@{}}', r'\toprule',
             r' & \multicolumn{4}{c}{California} & \multicolumn{4}{c}{Italy} \\',
             r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',
             r'Forecast & Native & Split & Sym. & Sym.~$0.5^\circ$ & Native & Split & Sym. & Sym.~$0.5^\circ$ \\',
             r'\midrule']
    for summary, forecasts in [(v2, ['etas', 'shift_0.2', 'shift_0.5', 'sharpen_0.5']),
                               (v1, ['box_0.2', 'box_0.5', 'uniform'])]:
        if forecasts[0] == 'box_0.2':
            lines.append(r'\midrule')
        for forecast in forecasts:
            values = []
            for region in ['california', 'italy']:
                cell = summary['cells'][region][f'{forecast}|pseudo']
                invalid = 100 * cell['native_not_valid'] / cell['applicable']
                values.append(f'{per_applicable(cell, "native"):.1f} ({invalid:.0f})')
                values += [f'{per_applicable(cell, arm):.1f}' for arm in ARMS[1:]]
            lines.append(f'{LABELS[forecast]} & ' + ' & '.join(values) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1', type=Path, required=True)
    parser.add_argument('--v2', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(build(json.loads(args.v1.read_text()), json.loads(args.v2.read_text())))
