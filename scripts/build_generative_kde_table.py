"""Build the cross-domain generative-model table from the frozen KDE-check summary."""
import argparse
import json
from pathlib import Path

ARMS = [('reuse', 'Reuse $A$'), ('reuse_pooled', r'Reuse $A\cup B$'), ('independent', 'Split'), ('symmetric', 'Symmetric')]


def build(summary):
    if not summary['calibration_gate_passed']:
        raise ValueError('Calibration gate failed; the table is not interpretable')
    cells = {(c['scenario'], c['d'], c['k'], c['arm']): c for c in summary['cells']}
    dims = sorted({c['d'] for c in summary['cells']})
    budgets = sorted({c['k'] for c in summary['cells']})
    columns = [(d, k) for d in dims for k in budgets]
    lines = [r'\begin{table}[t]', r'\centering\footnotesize', r'\setlength{\tabcolsep}{3pt}',
             r'\caption{A sample-based typicality check of a generative model outside seismology: a Gaussian '
             r'mixture fitted to PCA projections of handwritten digits, scored by a Parzen-window (Gaussian KDE) '
             r'log density with Scott'"'"r's bandwidth. Rejection rate (\%) at $\alpha=0.05$, 2{,}000 panels per '
             r'cell, $K$ samples per bank. Top: observation drawn from the mixture itself (correct model); all 16 '
             r'Bonferroni intervals of the repairs contain 5\%. Bottom: observation is a held-out real digit.}',
             r'\label{tab:kde}', r'\begin{tabular}{@{}l' + 'r' * len(columns) + '@{}}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{{len(budgets)}}}{{c}}{{$d={d}$}}' for d in dims) + r' \\',
             ''.join(rf'\cmidrule(lr){{{2 + i * len(budgets)}-{1 + (i + 1) * len(budgets)}}}' for i in range(len(dims))),
             'Arm & ' + ' & '.join(f'{k:,}'.replace(',', '{,}') for _, k in columns) + r' \\']
    for scenario, title in [('null', 'Correct model'), ('real', 'Real held-out digit')]:
        lines += [r'\midrule', rf'\multicolumn{{{1 + len(columns)}}}{{@{{}}l}}{{\emph{{{title}}}}} \\']
        for arm, label in ARMS:
            lines.append(f'{label} & ' + ' & '.join(f'{100 * cells[scenario, d, k, arm]["rate"]:.1f}'
                                                    for d, k in columns) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(build(json.loads(args.summary.read_text())))
