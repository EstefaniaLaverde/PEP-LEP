"""
plot_article_figures.py  (code/experiments/article_figures/)

Article versions of two thesis figures, without the Z-channel curves:
  exponent_vs_noise_article   from 5_4_asymptotic_comparison/figures/exponents.csv
  less_cost_vs_noise_article  from 5_5_less_cost_estimate/figures/less_cost_table.csv
                              and less_cost_crossovers.csv
It only reads the tables written by cost_model.py and less_cost_estimate.py,
so it changes none of the thesis figures. Plain python3 (pandas + matplotlib).

Usage: python3 plot_article_figures.py [--out DIR]
"""
import argparse
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from plot_style import REP_COLORS, REP_LABELS, add_channel_axes, save, subfamily_color, subfamily_label  # noqa: E402

EXP = os.path.join(_THIS_DIR, '..', '5_4_asymptotic_comparison', 'figures')
LESS = os.path.join(_THIS_DIR, '..', '5_5_less_cost_estimate', 'figures')
Z_FAMILIES = {'z_alpha0', 'z_beta0'}
STRATEGY_STYLE = {'naive': ':', 'guided': '-', 'weighted': '--'}
BASELINES = {'T_lower': 120, 'T_upper': 122}


def exponents(out):
    df = pd.read_csv(os.path.join(EXP, 'exponents.csv'))
    df = add_channel_axes(df[~df.family.isin(Z_FAMILIES)])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, rep in zip(axes, ['monomial_based', 'list_based']):
        for subfam, sub in df[df.representation == rep].groupby('subfamily'):
            sub = sub.sort_values('x')
            ax.plot(sub['x'], sub['exp_naive'], ':', marker='o', color=subfamily_color(subfam))
            ax.plot(sub['x'], sub['exp_guided'], '-', marker='s', color=subfamily_color(subfam),
                    label=subfamily_label(subfam))
        ax.set_xscale('log')
        ax.set_xlabel('flip probability x (see legend)')
        ax.set_title(f'{REP_LABELS[rep]} (n = 252); dotted: naive, solid: guided', fontsize=9)
    axes[0].set_ylabel('exponent per coordinate')
    axes[0].legend(fontsize=7)
    save(fig, out, 'exponent_vs_noise_article')


def less_cost(out):
    best = pd.read_csv(os.path.join(LESS, 'less_cost_table.csv'))
    alpha_beta = best['channel'].str.extract(r'a([0-9.]+)_b([0-9.]+)').astype(float)
    sym_p = best['channel'].str.extract(r'sym_p([0-9.]+)')[0].astype(float)
    best['alpha'] = alpha_beta[0].fillna(sym_p)
    best['beta'] = alpha_beta[1].fillna(sym_p)
    best = best[~best.family.isin(Z_FAMILIES)]
    best = add_channel_axes(best)
    cross = pd.read_csv(os.path.join(LESS, 'less_cost_crossovers.csv'))
    panels = ['symmetric'] + sorted(s for s in set(best.subfamily) if s.startswith('asymmetric'))
    ncols = 3
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), sharey=True, squeeze=False)
    for ax, fam in zip(axes.flat, panels):
        for rep in ['monomial_based', 'list_based']:
            for strat in ['naive', 'guided', 'weighted']:
                sub = best[(best.subfamily == fam) & (best.representation == rep)
                           & (best.strategy == strat)].sort_values('x')
                ax.plot(sub['x'], sub['log2_T_leak'].clip(upper=200), STRATEGY_STYLE[strat], marker='o',
                        color=REP_COLORS[rep], label=f'{REP_LABELS[rep]}, {strat}')
        for _, c in cross[cross.curve == fam].iterrows():
            ax.axvline(c['crossover_x'], color=REP_COLORS[c['representation']],
                       linestyle=STRATEGY_STYLE[c['strategy']], linewidth=0.8)
        for name, val in BASELINES.items():
            ax.axhline(val, color='#c0392b', linewidth=1, linestyle='--' if name == 'T_lower' else '-.')
        ax.set_xscale('log')
        ax.set_title(subfamily_label(fam), fontsize=9)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel(r'$\min_w \log_2 T_{\mathrm{leak}}(w)$')
    fig.supxlabel('flip probability x (see panel titles)', fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    axes[0, 0].legend(fontsize=7)
    save(fig, out, 'less_cost_vs_noise_article')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(_THIS_DIR, 'figures'))
    out = ap.parse_args().out
    exponents(out)
    less_cost(out)
