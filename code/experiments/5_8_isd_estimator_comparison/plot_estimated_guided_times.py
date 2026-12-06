"""
plot_estimated_guided_times.py  (code/experiments/5_8_isd_estimator_comparison/)

Estimated-time version of plot_times_single.py for one code length n
(k = n/2, q = 127). Instead of the measured repair time, every run of
Section 5.6 is placed at its *estimated* time: the expected number of
iterations predicted by Proposition (avoid, min-overlap / weighted / naive),
evaluated at the true (nu, u, eps) of the run (column expected_trials_pred),
times the measured time of one Gaussian elimination t_GE
(figures/calibration_t_GE.csv). The estimated times of Prange, Lee-Brickell
and Stern from CryptographicEstimators are converted with the same t_GE, so
all the quantities in the plot are estimates on the same scale.

Runs whose predicted success probability is zero (every information set must
contain an error coordinate missed by B) have infinite estimated cost and are
drawn on a band at the top of the plot.

Output in figures/: est_times_n{n}.{pdf,png}.
Usage: python3 plot_estimated_guided_times.py --n 252
"""
import argparse
import math
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_style import REP_COLORS, read_csvs, save  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')
RESULTS_5_6 = os.path.join(_THIS_DIR, '..', '5_6_measured_repair', 'results')
Q = 127
GENERIC = ['Prange', 'LeeBrickell', 'Stern']
GENERIC_LABELS = {'Prange': 'Prange (estimated)', 'LeeBrickell': 'Lee-Brickell (estimated)', 'Stern': 'Stern (estimated)'}
GENERIC_STYLE = {'Prange': ('#9e9e9e', '-'), 'LeeBrickell': ('#7f7f7f', '--'), 'Stern': ('#3d3d3d', '-.')}
REP_MARKERS = {'monomial_based': 'o', 'list_based': 's'}
REP_NAMES = {'monomial_based': 'matrix', 'list_based': 'two-vector'}
NAIVE_COLOR, NAIVE_MARKER = '#000000', '^'


def main(N):
    K = N // 2
    est = pd.read_csv(os.path.join(FIG, 'sdfq_estimator_costs_by_n.csv'))
    est = est[est.n == N].set_index('eps')
    t_ge = float(pd.read_csv(os.path.join(FIG, 'calibration_t_GE.csv')).set_index('n').loc[N, 't_GE_s'])
    runs = read_csvs(os.path.join(RESULTS_5_6, 'repair_5_6_shard*.csv'))
    runs = runs[(runs.n == N) & runs.algorithm.isin(['naive_prange', 'guided_prange'])]
    limit = float(runs['time_limit_s'].max())
    eps_unique = int(est['Prange'].astype(float).idxmax())
    ok_eps = runs.loc[(runs.algorithm == 'guided_prange') & (runs.outcome == 'correct'), 'eps']
    EPS_MAX = min(eps_unique, 5 * math.ceil((int(ok_eps.max()) + 3) / 5))
    r = runs[(runs.eps >= 1) & (runs.eps <= EPS_MAX)].copy()
    r['t_est'] = r['expected_trials_pred'] * t_ge
    inf_mask = r['expected_trials_pred'].isna() | ~np.isfinite(r['expected_trials_pred'])

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = np.arange(1, EPS_MAX + 1)
    gen = {}
    for a in GENERIC:
        color, ls = GENERIC_STYLE[a]
        log2_ge = est.loc[xs, a].astype(float).values - 3 * np.log2(N - K)
        gen[a] = (2.0 ** log2_ge) * t_ge
        ax.plot(xs, gen[a], ls, color=color, linewidth=1.6, label=GENERIC_LABELS[a])
    finite_max = max(r.loc[~inf_mask, 't_est'].max(), max(v.max() for v in gen.values()))
    top = 10.0 ** (math.ceil(math.log10(finite_max)) + 2)
    if (r.algorithm == 'naive_prange').any():
        nv = r[(r.algorithm == 'naive_prange')]
        f, i = nv[~inf_mask.loc[nv.index]], nv[inf_mask.loc[nv.index]]
        ax.scatter(f['eps'], f['t_est'], s=20, marker=NAIVE_MARKER, color=NAIVE_COLOR, alpha=0.55,
                   label=f'Naive Prange ({len(f)})')
        if len(i):
            ax.scatter(i['eps'], np.full(len(i), top), s=24, marker=NAIVE_MARKER, facecolors='none',
                       edgecolors=NAIVE_COLOR, linewidths=1.0)
    g = r[r.algorithm == 'guided_prange']
    for rep in ['monomial_based', 'list_based']:
        gr = g[g.representation == rep]
        f, i = gr[~inf_mask.loc[gr.index]], gr[inf_mask.loc[gr.index]]
        ax.scatter(f['eps'], f['t_est'], s=22, marker=REP_MARKERS[rep], color=REP_COLORS[rep], alpha=0.85,
                   label=f'Guided Prange, {REP_NAMES[rep]} ({len(f)})')
        if len(i):
            ax.scatter(i['eps'], np.full(len(i), top), s=26, marker=REP_MARKERS[rep], facecolors='none',
                       edgecolors=REP_COLORS[rep], linewidths=1.1,
                       label=f'Guided Prange, {REP_NAMES[rep]}, infinite ({len(i)})')
    ax.axhline(limit, color='#c0392b', linestyle=':', linewidth=1)
    ax.text(1, limit * 3, f'time limit of the experiments ({limit:.0f} s)', fontsize=8, color='#c0392b')
    ax.axhline(top / 10, color='#bbbbbb', linewidth=0.6)
    ax.text(EPS_MAX - 0.5, top * 2.2, 'infinite', fontsize=8, color='#555555', ha='right')
    ax.set_yscale('log')
    ax.set_xlim(0, EPS_MAX)
    ax.set_ylim(top=top * 30)
    ax.set_xlabel(r'error weight $\varepsilon$ of the induced SDP instance')
    ax.set_ylabel('estimated time (seconds)')
    ax.set_title(rf'Estimated repair time at $(n,k,q)=({N},{K},{Q})$', fontsize=10)
    ax.legend(fontsize=7.5, loc='upper left')
    fig.tight_layout()
    save(fig, FIG, f'est_times_n{N}')
    gm = g[~inf_mask.loc[g.index]]
    print(f"n={N}: t_GE={t_ge:.2e}s, eps<= {EPS_MAX}; guided finite {len(gm)}, infinite {int(inf_mask.loc[g.index].sum())}; "
          f"guided est. time median {gm.t_est.median():.3g}s, share below limit {(gm.t_est<=limit).mean():.2f}")
    for rep in ['monomial_based', 'list_based']:
        x = gm[gm.representation == rep]
        print(f"  {rep}: max eps with est<=limit: {x.loc[x.t_est<=limit,'eps'].max()}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=252)
    main(ap.parse_args().n)
