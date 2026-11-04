"""Build the preprint's evidence figures from recorded run summaries; no number is typed by hand.

limit_parity: the limit law of Theorem 1 against the frozen same-panel null cells.
real_forecast_evidence: calibration and known-wrong power on the ETAS banks.
benchmark_cancellation: benchmark-scale rejections split by whether an event was removed.
generative_kde_bias: the Parzen-window check against dimension.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'results/runs'
ALPHA = 0.05
INK, MUTED = '0.15', '0.45'
NATIVE, REUSE, SPLIT, SYMMETRIC, COARSE = '#c0392b', '#8e44ad', '#2471a3', '#17a589', '#9a7d0a'
CAL_ARMS = [('native', 'Native', NATIVE, 's'), ('reuse_pooled', r'Reuse $A\cup B$', REUSE, 'D'),
            ('independent', 'Split', SPLIT, '^'), ('symmetric', 'Symmetric', SYMMETRIC, 'o')]
WRONG_ROWS = [('shift_0.2', 'Shifted\n0.2°', 2), ('shift_0.5', 'Shifted\n0.5°', 2), ('sharpen_0.5', 'Over-\nsharp', 2),
              ('box_0.2', 'Scatter\n0.2°', 1), ('box_0.5', 'Scatter\n0.5°', 1), ('uniform', 'Uniform', 1)]


def load(name):
    return json.loads((RUNS / name).read_text())


def parity_points(rows, ties):
    """Observed against predicted, with the same pairs and exact recount as tables/native_theory.tex."""
    limit, approximation = [], []
    for r in rows:
        o, t = r['observed'], r['type_limit']
        exact = ties.get(r['scenario']) if r['k'] == 256 else None
        limit.append((t['invalid'], o['native']['invalid']))
        native = o['native']['rate']
        for rule in ['native', 'native_midrank', 'native_strict']:
            reference = o[rule]['rate']
            if exact:
                reference = exact[f'{rule}_exact_rejected'] / exact['valid_panels']
            if rule == 'native':
                native = reference
            limit.append((t['limit'][rule], reference))
        approximation.append((r['normal_approximation'], native))
    return limit, approximation


def cancellation_counts(rows):
    """Rejections per arm on pseudo-observations, split by whether the native test removed an event."""
    tests = [r for r in rows if r['kind'] == 'pseudo' and r['events'] > 0]
    rejected = lambda r, arm: r[arm] is not None and r[arm] < ALPHA
    counts = {arm: {group: sum(rejected(r, arm) for r in tests if (r['removed'] > 0) == removed)
                    for group, removed in (('kept', False), ('removed', True))}
              for arm, *_ in CAL_ARMS}
    only_reuse = [r for r in tests if rejected(r, 'reuse_pooled') and not rejected(r, 'native')]
    return dict(counts=counts, tests=len(tests), removed=sum(r['removed'] > 0 for r in tests),
                reuse_only=len(only_reuse), reuse_only_removed=sum(r['removed'] > 0 for r in only_reuse),
                native_only=sum(rejected(r, 'native') and not rejected(r, 'reuse_pooled') for r in tests))


def wrong_cells():
    v1, v2 = load('wrong_forecast_audit_20261101_v1/summary.json'), load('wrong_forecast_audit_v2_20261101_v1/summary.json')
    return {region: {key: {1: v1, 2: v2}[version]['cells'][region][f'{key}|pseudo'] for key, _, version in WRONG_ROWS}
            for region in ('california', 'italy')}


def style(plt):
    plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                         'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'hatch.linewidth': .5,
                         'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'axes.labelcolor': INK, 'text.color': INK})


def save(fig, output):
    fig.savefig(output.with_suffix('.pdf'))
    fig.savefig(output.with_suffix('.png'), dpi=300)


def plot_parity(plt, output):
    theory = load('native_limit_theory_20261101_v1/predictions.json')
    limit, approximation = parity_points(theory['rows'], load('native_exact_ties_20261101_v1/summary.json'))
    gap = max(abs(a - b) for a, b in limit)
    fig, ax = plt.subplots(figsize=(3.3, 2.75))
    ax.plot([0, 100], [0, 100], color=MUTED, lw=.7, ls='--', zorder=1)
    ax.scatter(*zip(*[(100 * a, 100 * b) for a, b in approximation]), s=20, marker='s', facecolors='white',
               edgecolors=MUTED, lw=.8, zorder=2, label=f'Approximation 1, native rule ({len(approximation)} rates)')
    ax.scatter(*zip(*[(100 * a, 100 * b) for a, b in limit]), s=14, color=INK, edgecolors='white', lw=.3, zorder=3,
               label=f'Theorem 1 ({len(limit)} rates, largest gap {100 * gap:.1f} points)')
    ax.set(xlabel='predicted (%)', ylabel='observed, ties counted exactly (%)', xlim=(-3, 103), ylim=(-3, 103))
    ax.set_aspect('equal')
    ax.legend(loc='upper left', frameon=False, fontsize=6, handletextpad=.3, borderaxespad=0)
    fig.tight_layout(pad=.3)
    save(fig, output)


def plot_real(plt, output):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    long_window, italy = load('long_window_etas_scoring_20261031_v1/summary.json'), load('italy_etas_scoring_20261031_v1/summary.json')
    bench = load('benchmark_scale_etas_scoring_20261102_v3/summary.json')['calibration']
    groups = [('California\n512 catalogs', long_window['pseudo']['all']), ('Italy\n512 catalogs', italy['pseudo']['all']),
              ('California\n10,000 catalogs', bench)]
    fig = plt.figure(figsize=(7.0, 4.1))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=.5, wspace=.16)
    ax = fig.add_subplot(grid[0, :])
    for g, (label, cell) in enumerate(groups):
        for a, (arm, name, color, marker) in enumerate(CAL_ARMS):
            rate, (lo, hi) = 100 * cell[arm]['rate'], [100 * v for v in cell[arm]['day_bootstrap_95']]
            x = g + (a - 1.5) * .17
            ax.errorbar([x], [rate], yerr=[[rate - lo], [hi - rate]], fmt=marker, color=color, ms=4.5, capsize=2,
                        lw=.9, mec='white', mew=.3)
            ax.text(x + .035, rate, f'{rate:.1f}', fontsize=5.8, va='center', ha='left')
    ax.axhline(5, color=MUTED, lw=.7, ls='--', zorder=0)
    ax.text(-.48, 5.3, 'nominal 5%', fontsize=5.8, color=MUTED, va='bottom', ha='left')
    ax.set_yscale('log')
    ax.set_yticks([.3, 1, 5, 20, 60], ['0.3', '1', '5', '20', '60'])
    ax.minorticks_off()
    ax.set(ylim=(.15, 90), xlim=(-.5, 2.55), ylabel='rejected (% of valid), log scale')
    ax.set_xticks(range(3), [g[0] for g in groups])
    ax.set_title('(a) Correct-model pseudo-observations: the repairs stay near 5% in every setting', fontsize=7, loc='left')
    ax.legend(handles=[Line2D([], [], ls='', marker=m, color=c, label=n) for _, n, c, m in CAL_ARMS], ncol=4, frameon=False,
              fontsize=6, loc='upper right', bbox_to_anchor=(1, 1.13), handletextpad=.1, columnspacing=1)
    cells = wrong_cells()
    bars = [('independent', 'Split', SPLIT), ('symmetric', 'Symmetric', SYMMETRIC), ('symmetric_grid_0.5', r'Symmetric, $0.5^\circ$ grid', COARSE)]
    for column, (region, title) in enumerate((('california', '(b) Known-wrong forecasts, California'), ('italy', '(c) Known-wrong forecasts, Italy'))):
        ax = fig.add_subplot(grid[1, column])
        for x, (key, _, _) in enumerate(WRONG_ROWS):
            cell = cells[region][key]
            n = cell['applicable']
            native, undefined = 100 * cell['native']['rejected'] / n, 100 * cell['native_not_valid'] / n
            ax.bar(x - .3, native, .19, color=NATIVE, lw=0)
            ax.bar(x - .3, undefined, .19, bottom=native, facecolor='white', edgecolor=NATIVE, hatch='//////', lw=.4)
            for b, (arm, _, color) in enumerate(bars):
                ax.bar(x - .1 + .2 * b, 100 * cell[arm]['rejected'] / n, .19, color=color, lw=0)
        ax.axhline(5, color=MUTED, lw=.7, ls='--', zorder=0)
        ax.set_xticks(range(len(WRONG_ROWS)), [r[1] for r in WRONG_ROWS])
        ax.tick_params(axis='x', length=0)
        ax.axvline(2.5, color='0.8', lw=.6, zorder=0)
        ax.text(1, 97, 'displaced or too sharp', fontsize=6, color=MUTED, ha='center', va='top')
        ax.text(4, 97, 'too diffuse', fontsize=6, color=MUTED, ha='center', va='top')
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=7, loc='left')
        if column == 0:
            ax.set_ylabel('% of applicable tests')
        else:
            ax.set_yticklabels([])
    handles = [Patch(color=NATIVE, label='Native rejects'), Patch(facecolor='white', edgecolor=NATIVE, hatch='//////', lw=.4, label='Native undefined'),
               *[Patch(color=c, label=n) for _, n, c in bars]]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=6, handlelength=1.4, columnspacing=1.2)
    fig.subplots_adjust(left=.065, right=.995, top=.945, bottom=.145)
    save(fig, output)


def plot_cancellation(plt, output):
    from matplotlib.patches import Patch
    rows = [json.loads(line) for line in (RUNS / 'benchmark_scale_etas_scoring_20261102_v3/rows.jsonl').read_text().splitlines()]
    c = cancellation_counts(rows)
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    arms = CAL_ARMS[::-1]
    for y, (arm, name, color, _) in enumerate(arms):
        kept, removed = c['counts'][arm]['kept'], c['counts'][arm]['removed']
        ax.barh(y, kept, .62, color=color, lw=0)
        ax.barh(y, removed, .62, left=kept, facecolor='white', edgecolor=color, hatch='//////', lw=.5)
        ax.text(kept + removed + 1.5, y, f'{kept} + {removed} = {kept + removed}', fontsize=6, va='center')
    ax.set_yticks(range(len(arms)), [a[1] for a in arms], color=INK)
    ax.tick_params(axis='y', length=0)
    ax.set(xlabel=f'correct-model tests rejected, of {c["tests"]}', xlim=(0, 155))
    ax.legend(handles=[Patch(color='0.45', label=f'no event removed ({c["tests"] - c["removed"]} tests)'),
                       Patch(facecolor='white', edgecolor='0.45', hatch='//////', lw=.5, label=f'event removed ({c["removed"]} tests)')],
              frameon=False, fontsize=6, loc='lower center', bbox_to_anchor=(.45, 1), ncol=2, handlelength=1.4, borderaxespad=0)
    fig.tight_layout(pad=.3)
    save(fig, output)
    return c


def plot_kde(plt, output):
    cells = load('generative_kde_check_20261101_v1/summary.json')['cells']
    arms = [('reuse', 'Reuse $A$', REUSE, 'D', ':'), ('reuse_pooled', r'Reuse $A\cup B$', REUSE, 'D', '-'),
            ('independent', 'Split', SPLIT, '^', '-'), ('symmetric', 'Symmetric', SYMMETRIC, 'o', '-')]
    dims = [2, 5, 10, 20]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), sharey=True)
    for ax, k in zip(axes, (128, 1024)):
        for arm, name, color, marker, line in arms:
            found = {c['d']: c for c in cells if c['scenario'] == 'null' and c['k'] == k and c['arm'] == arm}
            ax.plot(range(4), [100 * found[d]['rate'] for d in dims], ls=line, marker=marker, color=color, lw=1.2, ms=3.5, label=name)
        ax.axhline(5, color=MUTED, lw=.7, ls='--', zorder=0)
        ax.set_xticks(range(4), dims)
        ax.set(xlabel='PCA dimension $d$', ylim=(-3, 103))
        ax.set_title(f'{k:,} samples per bank', fontsize=7, loc='left')
    axes[0].set_ylabel('correct model rejected (%)')
    axes[0].legend(frameon=False, fontsize=6, loc='upper left', handlelength=2.2)
    fig.tight_layout(pad=.3)
    save(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, default=ROOT / 'paper/r18_consolidated_20261030_v1')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    figures = args.paper / 'figures'
    plot_parity(plt, figures / 'limit_parity')
    plot_real(plt, figures / 'real_forecast_evidence')
    print(json.dumps(plot_cancellation(plt, figures / 'benchmark_cancellation')))
    plot_kde(plt, figures / 'generative_kde_bias')


if __name__ == '__main__':
    main()
