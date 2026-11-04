"""Figure: same-panel null rejection by arm, isolating ties, removal and in-sample reuse."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/runs/catalog_same_panel_repair_20261030_v1'
NULLS = [('null_uniform_2', 'Uniform, $\\lambda=2$'), ('null_hotspot_2', 'Hotspot, $\\lambda=2$'),
         ('null_uniform_20', 'Uniform, $\\lambda=20$'), ('null_hotspot_20', 'Hotspot, $\\lambda=20$')]
ARMS = [('native', 'pyCSEP S-test', '#c0392b'), ('native_strict', 'strict ties', '#e67e22'),
        ('reuse_pooled', 'reuse $A\\cup B$ (smoothed, no removal)', '#8e44ad'),
        ('independent', 'split', '#2471a3'), ('symmetric', 'symmetric', '#17a589')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((RUN / 'summary.json').read_text())
    cells = {(c['scenario'], c['k'], c['arm']): c for c in summary['cells']}
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    width = .16
    for ax, (k, title) in zip(axes, [(256, '512 simulated catalogs'), (5000, '10,000 simulated catalogs')]):
        x = np.arange(len(NULLS))
        for i, (arm, label, color) in enumerate(ARMS):
            rates = [cells[s, k, arm]['rejection_rate_valid'] for s, _ in NULLS]
            ax.bar(x + (i - 2) * width, rates, width, color=color, label=label)
        ax.axhline(.05, color='0.4', lw=.8, ls='--')
        ax.set_yscale('symlog', linthresh=.05, linscale=1.0)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, .05, .2, .5, 1], ['0', '5%', '20%', '50%', '100%'])
        ax.set_xticks(x, [label.replace(', ', '\n') for _, label in NULLS], fontsize=7)
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel('null rejection rate')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(pad=.4, rect=(0, .1, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix('.pdf'))
    fig.savefig(args.output.with_suffix('.png'), dpi=200)


if __name__ == '__main__':
    main()
