"""Build tables/long_window.tex from the frozen long-window ETAS scoring summaries (California and Italy)."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGIONS = [('California, 705 days, 2007--2020', ROOT / 'results/runs/long_window_etas_scoring_20261031_v1/summary.json'),
           ('Italy, 715 days, 2012--2024', ROOT / 'results/runs/italy_etas_scoring_20261031_v1/summary.json')]
COLUMNS = [('pseudo', 'all'), ('pseudo', 'sequence'), ('real', 'all'), ('real', 'high_activity')]
ARMS = [('native', 'Native (invalid)'), ('reuse_pooled', r'Reuse $A\cup B$'), ('independent', 'Split'), ('symmetric', 'Symmetric')]


def cell(group, arm):
    value = group[arm]
    text = f"{100 * value['rate']:.1f} {{\\footnotesize[{100 * value['day_bootstrap_95'][0]:.1f}, {100 * value['day_bootstrap_95'][1]:.1f}]}}"
    if arm == 'native':
        text += f" ({100 * group['native_not_valid'] / group['applicable']:.1f})"
    return text


def block(name, path):
    summary = json.loads(path.read_text())
    if summary['scored_days'] != summary['registered_days'] or summary['failed_days']:
        raise ValueError(f'{path} scoring is incomplete')
    groups = [summary[kind][column] for kind, column in COLUMNS]
    counts = ' & '.join(f"{g['applicable']:,}".replace(',', '{,}') for g in groups)
    rows = '\n'.join(f"{label} & " + ' & '.join(cell(g, arm) for g in groups) + r' \\' for arm, label in ARMS)
    return f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\\nApplicable tests & {counts} \\\\\n{rows}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, required=True)
    args = parser.parse_args()
    body = '\n\\midrule\n'.join(block(name, path) for name, path in REGIONS)
    table = rf"""\begin{{table}}[t]
\centering\small
\setlength{{\tabcolsep}}{{4pt}}
\caption{{ETAS over two pre-registered long windows, 256 catalogs per bank. California: 681 weekly days and 28 days after the El Mayor--Cucapah and Ridgecrest mainshocks (published EarthquakeNPP parameters). Italy: 679 weekly days and 42 days after the Emilia, Amatrice and Norcia mainshocks (parameters fitted once on 2006--2011). Left: ten pseudo-observations per day from the correct model (calibration). Right: the real observation of each day (decisions, not error rates). Rejection rate (\%) among valid results at $\alpha=0.05$ with 95\% intervals from a bootstrap over days; native invalid share in parentheses.}}
\label{{tab:long}}
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Correct-model pseudo-observations}} & \multicolumn{{2}}{{c}}{{Real observations}} \\
\cmidrule(lr){{2-3}}\cmidrule(l){{4-5}}
Arm & All days & Aftershock windows & All days & Most active third \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (args.paper / 'tables/long_window.tex').write_text(table)
    print(table)


if __name__ == '__main__':
    main()
