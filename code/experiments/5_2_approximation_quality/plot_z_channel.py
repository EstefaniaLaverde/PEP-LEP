"""
plot_z_channel.py  (code/experiments/5_2_approximation_quality/)

Figures and summary numbers for Section 5.2.3 (Z-channels), from
results/z_channel_comparison*.csv (run_z_channel_sweep.py), compared with the
asymmetric experiment of Section 5.2.1
(strategies/07_list_based_prediction_and_repair/runs/representation_noise_comparison.csv).

Outputs in figures/:
  z_row_accuracy_vs_p   row accuracy vs the nonzero flip probability p (log scale), one panel
                        per Z direction, curves per representation, with the asymmetric
                        reference of 5.2 that has the same dominant probability:
                          alpha = 0 , beta = p  vs  asymmetric alpha = 0.001 (smallest), beta = p
                          beta = 0 , alpha = p  vs  asymmetric beta = 0.01 (smallest),  alpha = p
  z_row_accuracy_n_q    row accuracy vs (n, q), one heatmap per Z direction and representation
  z_list_components     two-vector representation: destination and scalar accuracy per direction
  z_summary.tex/.csv    mean row accuracy per direction, representation and p (over n and q)

Usage: python3 plot_z_channel.py   (any Python with pandas + matplotlib; Sage not needed)
"""
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_style import REP_COLORS, REP_LABELS, keep_current_grid, read_csvs, save, save_table  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')
ASYM_CSV = os.path.join(_THIS_DIR, '..', '..', 'strategies', '07_list_based_prediction_and_repair', 'runs',
                        'representation_noise_comparison.csv')
DIRECTION_LABELS = {'z_alpha0': r'$\alpha=0$ (only $1\to0$)', 'z_beta0': r'$\beta=0$ (only $0\to1$)'}
DIRECTION_STYLE = {'z_alpha0': '-', 'z_beta0': '--'}


def main():
    z = read_csvs(os.path.join(_THIS_DIR, 'results', 'z_channel_comparison*.csv'))
    z = keep_current_grid(z).drop_duplicates(subset=['n', 'q', 'alpha', 'beta', 'seed', 'representation'], keep='last')
    z['p'] = np.where(z['channel'] == 'z_alpha0', z['beta'], z['alpha'])

    # --- Figure 1: row accuracy vs p, one panel per Z direction ---
    asym = pd.read_csv(ASYM_CSV) if os.path.exists(ASYM_CSV) else None
    references = {'z_alpha0': ('alpha', 0.001, 'beta', r'asymmetric $\alpha=0.001$, $\beta=p$'),
                  'z_beta0': ('beta', 0.01, 'alpha', r'asymmetric $\beta=0.01$, $\alpha=p$')}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, ch in zip(axes, ['z_alpha0', 'z_beta0']):
        for rep in ['monomial_based', 'list_based']:
            g = z[(z.channel == ch) & (z.representation == rep)].groupby('p')['row_accuracy'].mean()
            ax.plot(g.index, g.values, '-', marker='o', color=REP_COLORS[rep], label=f'{REP_LABELS[rep]}, Z-channel')
            if asym is not None:
                fixed, val, varying, text = references[ch]
                r = asym[np.isclose(asym[fixed], val) & (asym.representation == rep)]
                g = r.groupby(varying)['row_accuracy'].mean()
                ax.plot(g.index, g.values, ':', marker='x', color=REP_COLORS[rep], label=f'{REP_LABELS[rep]}, {text}')
        ax.set_xscale('log')
        ax.set_title(DIRECTION_LABELS[ch], fontsize=9)
        ax.set_xlabel('nonzero flip probability $p$')
        ax.legend(fontsize=7)
    axes[0].set_ylabel('row accuracy')
    axes[0].set_ylim(0, 1.02)
    save(fig, FIG, 'z_row_accuracy_vs_p')

    # --- Figure 2: heatmaps over (n, q) ---
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for r, ch in enumerate(['z_alpha0', 'z_beta0']):
        for c, rep in enumerate(['monomial_based', 'list_based']):
            ax = axes[r, c]
            piv = z[(z.channel == ch) & (z.representation == rep)].pivot_table(
                index='q', columns='n', values='row_accuracy', aggfunc='mean')
            im = ax.imshow(piv.values, cmap='GnBu', vmin=0, vmax=1, aspect='auto', origin='lower')
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    val = piv.values[i, j]
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8,
                            color='white' if val > 0.6 else 'black')
            ax.set_xticks(range(piv.shape[1]), piv.columns)
            ax.set_yticks(range(piv.shape[0]), piv.index)
            ax.set_title(f'{REP_LABELS[rep]}, {DIRECTION_LABELS[ch]}', fontsize=9)
            ax.grid(False)
            if r == 1:
                ax.set_xlabel('$n$')
            if c == 0:
                ax.set_ylabel('$q$')
    fig.colorbar(im, ax=axes, shrink=0.8, label='mean row accuracy')
    save(fig, FIG, 'z_row_accuracy_n_q')

    # --- Figure 3: destination / scalar components (two-vector) ---
    lb = z[z.representation == 'list_based']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, comp, title in [(axes[0], 'perm_accuracy', 'destination'), (axes[1], 'value_accuracy', 'scalar')]:
        for ch in ['z_alpha0', 'z_beta0']:
            g = lb[lb.channel == ch].groupby('p')[comp].mean()
            ax.plot(g.index, g.values, DIRECTION_STYLE[ch], marker='o', color=REP_COLORS['list_based'],
                    label=DIRECTION_LABELS[ch])
        ax.set_title(f'two-vector: {title} accuracy', fontsize=9)
        ax.set_xscale('log')
        ax.set_xlabel('nonzero flip probability $p$')
    axes[0].set_ylabel('accuracy')
    axes[0].legend(fontsize=8)
    save(fig, FIG, 'z_list_components')

    # --- Summary table ---
    t = z.groupby(['channel', 'representation', 'p'])['row_accuracy'].mean().unstack('p').reset_index()
    t.columns = [str(c) for c in t.columns]
    save_table(t, FIG, 'z_summary')


if __name__ == '__main__':
    main()
