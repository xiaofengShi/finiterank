"""Figure: native pyCSEP spatial-test behaviour across simulation budgets under correct forecasts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / 'results/runs/catalog_calibration_formal_20261027_v2/summary.json'
BUDGET = ROOT / 'results/runs/catalog_10000_budget_20261027_v2/summary.json'
CHECK = ROOT / 'results/runs/native_reimplementation_check_20261030_v1/comparison.jsonl'
NULLS = [('null_uniform_2', 'uniform', 2, 'Uniform, $\\lambda=2$'), ('null_hotspot_2', 'hotspot', 2, 'Hotspot, $\\lambda=2$'),
         ('null_uniform_20', 'uniform', 20, 'Uniform, $\\lambda=20$'), ('null_hotspot_20', 'hotspot', 20, 'Hotspot, $\\lambda=20$')]
KS = [64, 256, 1024, 5000]


def series():
    primary = json.loads(PRIMARY.read_text())['cells']
    budget = json.loads(BUDGET.read_text())['cells']
    strict = {}
    for line in CHECK.read_text().splitlines():
        row = json.loads(line)
        source, kind, spatial, rate, k = row['cell']
        if kind != 'null' or source not in ('primary', 'budget'):
            continue
        mine = row['mine']
        cell = strict.setdefault((spatial, rate, k), [0, 0])
        if mine['p'] is not None:
            cell[0] += 1
            cell[1] += mine['below'] / mine['m'] < .05
    out = {}
    for scenario, spatial, rate, _ in NULLS:
        rows = dict(native=[], independent=[], invalid=[], strict=[])
        for k in KS:
            if k == 5000:
                cells = {c['arm']: c for c in budget if c['scenario'] == scenario}
                native, independent = cells['native'], cells['independent']
                invalid = native['invalid'] / native['total']
            else:
                cells = {c['arm']: c for c in primary if c['scenario'] == scenario and c['k'] == k}
                native, independent = cells['native_2k'], cells['independent_smoothed_k_plus_k']
                invalid = native['abstained'] / native['total']
            rows['native'].append(native['rejected'] / native['valid'])
            rows['independent'].append(independent['rejected'] / independent['valid'])
            rows['invalid'].append(invalid)
            valid, rejected = strict[spatial, rate, k]
            rows['strict'].append(rejected / valid)
        out[scenario] = rows
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = series()
    budgets = [2 * k for k in KS]
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4), sharey=True)
    for ax, (scenario, _, _, label) in zip(axes, NULLS):
        rows = data[scenario]
        ax.axhline(.05, color='0.5', lw=.8, ls='--')
        ax.plot(budgets, rows['native'], 'o-', color='#c0392b', lw=1.4, ms=3.5, label='pyCSEP S-test')
        ax.plot(budgets, rows['strict'], 's:', color='#e67e22', lw=1.1, ms=3, label='same, strict ties')
        ax.plot(budgets, rows['independent'], '^-', color='#2471a3', lw=1.4, ms=3.5, label='independent reference')
        ax.bar(budgets, rows['invalid'], width=[b * .35 for b in budgets], color='0.85', zorder=0,
               label='native invalid (all panels)')
        ax.set_xscale('log')
        ax.set_xticks(budgets, ['128', '512', '2k', '10k'])
        ax.set_title(label, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_xlabel('simulated catalogs')
    axes[0].set_ylabel('rejection rate at $\\alpha=0.05$')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(pad=.4, w_pad=.6, rect=(0, .1, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix('.pdf'))
    fig.savefig(args.output.with_suffix('.png'), dpi=200)
    print(json.dumps(data, indent=1))


if __name__ == '__main__':
    main()
