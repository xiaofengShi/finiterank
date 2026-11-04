"""Build the benchmark-scale ETAS table from the frozen scoring summary."""
import argparse
import json
from pathlib import Path

ARMS = [('native', 'Native'), ('reuse_pooled', r'Reuse $A\cup B$'), ('independent', 'Split'), ('symmetric', 'Symmetric')]


def build(summary):
    if not summary['repairs_calibrated']:
        raise ValueError('Repairs failed the calibration check; the table is not interpretable')
    pseudo, real = summary['calibration'], summary['real_rates']
    lines = [r'\begin{table}[t]', r'\centering\small',
             r'\caption{The S-test at the EarthquakeNPP scale: 10{,}000 ETAS catalogs per day on '
             f'{summary["scored_days"]} ComCat days (2007--2020, including seven Ridgecrest days), the native test '
             r'computed by our re-implementation on pseudo-observations and by pyCSEP on real days, as the benchmark runs it. Left: ten correct-model pseudo-observations per day '
             f'({pseudo["applicable"]} applicable, {pseudo["native_not_valid"]} without a native result), '
             r'rejection rate (\%) among valid results with 95\% day-bootstrap intervals. Right: rejections '
             f'among the {summary["real_applicable"]} real days with events.' + '}',
             r'\label{tab:benchmark}', r'\begin{tabular}{@{}lrr@{}}', r'\toprule',
             r'Arm & Correct-model pseudo-observations & Real days \\', r'\midrule']
    for arm, label in ARMS:
        lo, hi = pseudo[arm]['day_bootstrap_95']
        lines.append(f'{label} & {100 * pseudo[arm]["rate"]:.1f} {{\\footnotesize[{100 * lo:.1f}, {100 * hi:.1f}]}} & '
                     f'{real[arm]["rejected"]}/{real[arm]["valid"]} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(build(json.loads(args.summary.read_text())))
