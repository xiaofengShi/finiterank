"""Build tables/native_theory.tex: the proportional-limit law of the native test (Theorem 1)
against the frozen same-panel null cells, with the exact-arithmetic recount of the sparse cells."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / 'results/runs/native_limit_theory_20261101_v1/predictions.json'
TIES = ROOT / 'results/runs/native_exact_ties_20261101_v1/summary.json'
LABELS = {'null_uniform_2': r'Uniform, $\lambda=2$', 'null_hotspot_2': r'Hotspot, $\lambda=2$',
          'null_uniform_20': r'Uniform, $\lambda=20$', 'null_hotspot_20': r'Hotspot, $\lambda=20$'}


def pct(x):
    return f'{100 * x:.1f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(PREDICTIONS.read_text())['rows']
    ties = json.loads(TIES.read_text())
    lines, gaps = [], []
    for r in rows:
        o, t = r['observed'], r['type_limit']
        exact = ties.get(r['scenario']) if r['k'] == 256 else None
        cells = []
        for rule in ['native', 'native_midrank', 'native_strict']:
            text = f"{pct(o[rule]['rate'])} / {pct(t['limit'][rule])}"
            reference = o[rule]['rate']
            if exact:
                reference = exact[f'{rule}_exact_rejected'] / exact['valid_panels']
                text += f" ({pct(reference)})"
            gaps.append(abs(reference - t['limit'][rule]))
            cells.append(text)
        gaps.append(abs(o['native']['invalid'] - t['invalid']))
        lines.append(f"{LABELS[r['scenario']]} & {r['catalogs']:,} & {r['mu_mean']:.2f} & "
                     f"{pct(o['native']['invalid'])} / {pct(t['invalid'])} & " + ' & '.join(cells) +
                     f" & {pct(r['normal_approximation'])} \\\\".replace(',', '{,}'))
    table = r"""\begin{table}[h]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{The limit law of \cref{thm:limit} against the eight null cells of the frozen same-panel experiment (10{,}000 panels each). Entries are observed / predicted (\%): the share of panels without a valid result, and the rejection rate among valid panels under the native (inclusive), mid-rank and strict tie rules. The prediction uses no fitted constant ($\bar\mu=2K\lambda/J$ is the mean pooled count per cell). In parentheses, for the two sparse cells: the same panels regenerated and recounted in exact integer arithmetic, which the theorem describes; pyCSEP's floating-point sums break some exact ties. Last column: \cref{approx:rate}.}
\label{tab:theory}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Null law & $2K$ & $\bar\mu$ & Invalid & Native & Mid-rank & Strict & Approx.~\ref{approx:rate} \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (args.paper / 'tables/native_theory.tex').write_text(table)
    print(table)
    print('max abs gap (pp, exact recount where available):', round(100 * max(gaps), 2))


if __name__ == '__main__':
    main()
