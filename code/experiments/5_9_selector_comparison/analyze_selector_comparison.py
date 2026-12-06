"""
analyze_selector_comparison.py  (code/experiments/5_9_selector_comparison/)

Figures and tables comparing the marginal (K_B = 1) and the
assignment-consistent error-region selectors, from the CSVs written by
run_selector_comparison.py. Plain python3 with pandas + matplotlib.

Outputs in figures/:
  selector_coverage_vs_n      (top) mean coverage u/eps, (bottom) fraction of instances with u = eps,
                              as a function of n, one panel per representation
  selector_region_size_vs_n   (top) mean |B| / (n - k), (bottom) fraction with |B| <= n - k
  selector_coverage_n252      coverage at n = 252 as a function of the flip probability,
                              one panel per (representation, channel family)
  selector_comparison_thesis  thesis figure: mean coverage and fraction with |B| <= n - k vs n
  selector_summary            table: per n, representation and selector configuration,
                              mean coverage, P[u = eps], mean |B|, mean |B|/(n-k), P[|B| <= n-k]

Usage: python3 analyze_selector_comparison.py [--preset main]
"""
import argparse
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_style import (REP_LABELS, FAMILY_LABELS, add_channel_axes, read_csvs, save,  # noqa: E402
                        save_table)

RESULTS_DIR = os.path.join(_THIS_DIR, 'results')
FIG = os.path.join(_THIS_DIR, 'figures')

# configuration label -> (color, linestyle, marker)
CONFIGS = {
    'marginal K_B=1': ('#0868ac', '-', 'o'),
    'assignment L=20, M_B=|A|': ('#fdae6b', ':', 's'),
    'assignment L=20, M_B=|B_marg|': ('#eb6834', '-', 's'),
    'assignment L=20, M_B=n-k': ('#a63603', '--', 's'),
    'assignment L=5, M_B=|B_marg|': ('#1baf7a', '-.', '^'),
}
BUDGET_TEXT = {'pred': '|A|', 'matched': '|B_marg|', 'cap': 'n-k'}


def config_label(row):
    if row['selector'] == 'marginal':
        return 'marginal K_B=1'
    return f"assignment L={int(row['L'])}, M_B={BUDGET_TEXT[row['budget']]}"


def load(preset):
    df = read_csvs(os.path.join(RESULTS_DIR, f'{preset}_selectors*.csv'))
    df = df.drop_duplicates(subset=['n', 'q', 'channel', 'representation', 'seed', 'selector', 'L', 'budget'])
    df['config'] = df.apply(config_label, axis=1)
    df['coverage'] = np.where(df['eps'] > 0, df['u'] / df['eps'].where(df['eps'] > 0, 1), np.nan)
    df['size_ratio'] = df['nu'] / (df['n'] - df['k'])
    return add_channel_axes(df)


def plot_vs_n(df, cols, ylabels, name, ylims):
    reps = ['monomial_based', 'list_based']
    fig, axes = plt.subplots(len(cols), 2, figsize=(10, 3.4 * len(cols)), sharex=True, squeeze=False)
    for r, (col, ylab, ylim) in enumerate(zip(cols, ylabels, ylims)):
        for c, rep in enumerate(reps):
            ax = axes[r][c]
            sub = df[df.representation == rep]
            for cfg, (color, ls, mk) in CONFIGS.items():
                g = sub[sub.config == cfg].groupby('n')[col].mean()
                if len(g):
                    ax.plot(g.index, g.values, ls, color=color, marker=mk, label=cfg)
            if col == 'size_ratio':
                ax.axhline(1.0, color='#c0392b', linewidth=0.8, linestyle=':')
            ax.set_ylim(*ylim)
            ax.set_xscale('log', base=2)
            ax.set_xticks(sorted(df['n'].unique()))
            ax.set_xticklabels(sorted(df['n'].unique()))
            if r == 0:
                ax.set_title(f"{REP_LABELS[rep]} representation", fontsize=10)
            if c == 0:
                ax.set_ylabel(ylab)
            if r == len(cols) - 1:
                ax.set_xlabel('code length $n$')
    axes[0][0].legend(fontsize=7.5, loc='lower left')
    fig.tight_layout()
    save(fig, FIG, name)


def plot_coverage_n252(df):
    sub = df[df.n == df.n.max()]
    fams = ['symmetric', 'asymmetric', 'z_alpha0', 'z_beta0']
    reps = ['monomial_based', 'list_based']
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2), sharey=True)
    for r, rep in enumerate(reps):
        for c, fam in enumerate(fams):
            ax = axes[r][c]
            s = sub[(sub.representation == rep) & (sub.family == fam)]
            for cfg, (color, ls, mk) in CONFIGS.items():
                g = s[s.config == cfg].groupby('x')['coverage'].mean()
                if len(g):
                    ax.plot(g.index, g.values, ls, color=color, marker=mk, markersize=4, label=cfg)
            ax.set_ylim(0, 1.02)
            if r == 0:
                ax.set_title(FAMILY_LABELS[fam], fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{REP_LABELS[rep]}\nmean coverage $u/\\varepsilon$")
            if r == 1:
                ax.set_xlabel(r'$\alpha$' if fam == 'z_beta0' else (r'$p$' if fam == 'symmetric' else r'$\beta$'))
    axes[0][0].legend(fontsize=7, loc='lower left')
    fig.suptitle(f"Coverage of the error support at $n={int(sub.n.max())}$ (asymmetric: mean over $\\alpha$)",
                 fontsize=10)
    fig.tight_layout()
    save(fig, FIG, f'selector_coverage_n{int(sub.n.max())}')


THESIS_LABELS = {
    'marginal K_B=1': r'Marginal, $K_B=1$',
    'assignment L=20, M_B=|A|': r'Assignment-consistent, $L=20$, $M_B=|A|$',
    'assignment L=20, M_B=|B_marg|': r'Assignment-consistent, $L=20$, $M_B=|B_{\mathrm{marg}}|$',
    'assignment L=20, M_B=n-k': r'Assignment-consistent, $L=20$, $M_B=n-k$',
    'assignment L=5, M_B=|B_marg|': r'Assignment-consistent, $L=5$, $M_B=|B_{\mathrm{marg}}|$',
}


def plot_thesis(df):
    """Thesis figure: (top) mean coverage u/eps, (bottom) fraction with |B| <= n - k, vs n."""
    reps = ['monomial_based', 'list_based']
    rows = [('coverage', r'mean coverage $u/\varepsilon$', (0.75, 1.0)),
            ('fits', r'fraction with $|B|\leq n-k$', (0.0, 1.02))]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2), sharex=True)
    ns = sorted(df['n'].unique())
    for r, (col, ylab, ylim) in enumerate(rows):
        for c, rep in enumerate(reps):
            ax = axes[r][c]
            sub = df[df.representation == rep]
            for cfg, (color, ls, mk) in CONFIGS.items():
                g = sub[sub.config == cfg].groupby('n')[col].mean()
                if len(g):
                    ax.plot(g.index, g.values, ls, color=color, marker=mk, markersize=5,
                            label=THESIS_LABELS[cfg])
            ax.set_ylim(*ylim)
            ax.set_xscale('log', base=2)
            ax.set_xticks(ns)
            ax.set_xticklabels(ns)
            if r == 0:
                ax.set_title(f"{REP_LABELS[rep]} representation", fontsize=10)
            if c == 0:
                ax.set_ylabel(ylab)
            if r == 1:
                ax.set_xlabel('code length $n$')
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, FIG, 'selector_comparison_thesis')


def summary(df):
    t = df.groupby(['n', 'representation', 'config']).agg(
        instances=('seed', 'size'),
        mean_coverage=('coverage', 'mean'),
        P_full_coverage=('covered_all', 'mean'),
        mean_nu=('nu', 'mean'),
        mean_size_ratio=('size_ratio', 'mean'),
        P_fits=('fits', 'mean'),
        mean_missed=('missed', 'mean'),
        median_t_select_s=('t_select_s', 'median'),
    ).reset_index()
    save_table(t, FIG, 'selector_summary', float_format='%.3f')
    with np.printoptions(precision=3):
        print(t.to_string(index=False, float_format=lambda x: f'{x:.3f}'))


def main(preset):
    df = load(preset)
    print(f"{len(df)} rows, n in {sorted(df.n.unique())}, configs: {sorted(df.config.unique())}")
    plot_vs_n(df, ['coverage', 'covered_all'],
              [r'mean coverage $u/\varepsilon$', r'fraction with $u=\varepsilon$'],
              'selector_coverage_vs_n', [(0, 1.02), (0, 1.02)])
    plot_vs_n(df, ['size_ratio', 'fits'],
              [r'mean $|B|/(n-k)$', r'fraction with $|B|\leq n-k$'],
              'selector_region_size_vs_n', [(0, 1.3), (0, 1.02)])
    plot_coverage_n252(df)
    plot_thesis(df)
    summary(df)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', default='main')
    main(ap.parse_args().preset)
