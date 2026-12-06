"""
plot_style.py  (code/experiments/common/)

Shared figure style for the Chapter 5 analysis scripts, matching the
figures already in the thesis (representation_noise_comparison*.ipynb):
two blues for the two representations, a fixed categorical order for the
channel families and the algorithms. Figures are saved as PDF (for LaTeX)
and PNG (for a quick look) in the section's figures/ folder.
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REP_COLORS = {'monomial_based': '#43a2ca', 'list_based': '#0868ac'}
REP_LABELS = {'monomial_based': 'Matrix', 'list_based': 'Two-vector'}
FAMILY_COLORS = {'symmetric': '#2a78d6', 'asymmetric': '#eb6834', 'z_alpha0': '#1baf7a', 'z_beta0': '#e87ba4'}
FAMILY_LABELS = {'symmetric': r'Symmetric ($\alpha=\beta=p$)', 'asymmetric': r'Asymmetric',
                 'z_alpha0': r'Z-channel ($\alpha=0$)', 'z_beta0': r'Z-channel ($\beta=0$)'}
# Flip probability shown on the x axis for each family (alpha = Pr[0->1] is the small one).
FAMILY_X = {'symmetric': 'alpha', 'asymmetric': 'beta', 'z_alpha0': 'beta', 'z_beta0': 'alpha'}
ASYM_ALPHA_COLORS = {0.001: '#fdd0a2', 0.005: '#fdae6b', 0.01: '#fd8d3c', 0.015: '#e6550d', 0.02: '#a63603'}


def add_channel_axes(df):
    """
    Adds to a results DataFrame (with columns family, alpha, beta):
      x          the flip probability that varies within the curve (FAMILY_X)
      subfamily  the curve it belongs to: the family, except that the asymmetric
                 family is split by alpha ('asymmetric a=0.005', ...)
    """
    df = df.copy()
    df['x'] = [a if FAMILY_X[f] == 'alpha' else b for f, a, b in zip(df['family'], df['alpha'], df['beta'])]
    df['subfamily'] = [f'asymmetric a={a:g}' if fam == 'asymmetric' else fam
                       for fam, a in zip(df['family'], df['alpha'])]
    return df


def subfamily_color(sub):
    if sub.startswith('asymmetric'):
        return ASYM_ALPHA_COLORS.get(float(sub.split('=')[1]), FAMILY_COLORS['asymmetric'])
    return FAMILY_COLORS[sub]


def subfamily_label(sub):
    if sub.startswith('asymmetric'):
        return rf'Asymmetric $\alpha={sub.split("=")[1]}$, x = $\beta$'
    return {'symmetric': r'Symmetric, x = $p$', 'z_alpha0': r'Z ($\alpha=0$), x = $\beta$',
            'z_beta0': r'Z ($\beta=0$), x = $\alpha$'}[sub]


ALG_COLORS = {'guided_prange': '#0868ac', 'weighted_prange': '#1baf7a', 'naive_prange': '#9e9e9e',
              'search_tree': '#eb6834'}
ALG_LABELS = {'guided_prange': 'Guided Prange (min-overlap)', 'weighted_prange': 'Guided Prange (weighted)',
              'naive_prange': 'Naive Prange', 'search_tree': 'Structured tree'}

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.grid': True, 'grid.color': '#e5e4e0',
    'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10, 'legend.frameon': False,
    'savefig.bbox': 'tight',
})


# The current channel grid (must match exp_common: alpha = Pr[0->1] small, beta = Pr[1->0] dominant).
GRID_ALPHAS = [0.001, 0.005, 0.01, 0.015, 0.02]
GRID_BETAS = [0.01, 0.05, 0.1, 0.15, 0.2]
GRID_SYMMETRIC = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]


def keep_current_grid(df):
    """
    Drops result rows produced with the channel grid used before Oct 16 (e.g. the
    old labels asym_b<beta>, or the Z-channel beta = 0 with alpha >= 0.05), so that
    old and new results can live in the same folder. Needs columns alpha and beta,
    and, when present, family / channel.
    """
    import numpy as np

    def isin(x, grid):
        return any(np.isclose(x, g) for g in grid)

    keep = []
    for _, r in df.iterrows():
        a, b = float(r['alpha']), float(r['beta'])
        label = str(r.get('channel', ''))
        if label.startswith('asym_b'):                          # old label (alpha fixed at 0.005)
            keep.append(False)
        elif a == 0:                                            # Z-channel alpha = 0
            keep.append(isin(b, GRID_BETAS))
        elif b == 0:                                            # Z-channel beta = 0
            keep.append(isin(a, GRID_ALPHAS))
        elif np.isclose(a, b):                                  # symmetric
            keep.append(isin(a, GRID_SYMMETRIC))
        else:                                                   # asymmetric grid
            keep.append(isin(a, GRID_ALPHAS) and isin(b, GRID_BETAS))
    dropped = len(df) - sum(keep)
    if dropped:
        print(f"  (ignoring {dropped} rows from the old channel grid)")
    return df[keep].copy()


def flip_prob(row):
    """The flip probability that identifies a channel within its family."""
    return row[FAMILY_X[row['family']]]


def read_csvs(pattern):
    """Concatenates every CSV matching a glob pattern (shards included)."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no results match {pattern}; run the experiment first")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def save(fig, figures_dir, name):
    os.makedirs(figures_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(figures_dir, f'{name}.{ext}'), dpi=200)
    plt.close(fig)
    print(f"  figure: {os.path.join(figures_dir, name)}.pdf")


def _latex_cell(v, float_format):
    if isinstance(v, float):
        if v != v:
            return '--'
        return float_format % v
    return str(v).replace('_', '\\_').replace('%', '\\%').replace('&', '\\&')


def save_table(df, figures_dir, name, float_format='%.2f'):
    """
    Writes a table both as CSV and as a LaTeX tabular (booktabs). The LaTeX is
    written by hand, so it does not depend on jinja2 (pandas' to_latex needs it).
    """
    os.makedirs(figures_dir, exist_ok=True)
    df.to_csv(os.path.join(figures_dir, f'{name}.csv'), index=False)
    cols = [str(c) for c in df.columns]
    with open(os.path.join(figures_dir, f'{name}.tex'), 'w') as f:
        f.write('\\begin{tabular}{' + 'l' * len(cols) + '}\n\\toprule\n')
        f.write(' & '.join(_latex_cell(c, float_format) for c in cols) + ' \\\\\n\\midrule\n')
        for row in df.itertuples(index=False):
            f.write(' & '.join(_latex_cell(v, float_format) for v in row) + ' \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    print(f"  table:  {os.path.join(figures_dir, name)}.tex")
