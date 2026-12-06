"""
plot_times_single.py  (code/experiments/5_8_isd_estimator_comparison/)

Single-panel version of plot_estimated_vs_measured_times.py for one code
length n (k = n/2, q = 127): estimated time of Prange, Lee-Brickell and Stern
(CryptographicEstimators, converted to seconds with the measured time of one
Gaussian elimination, figures/calibration_t_GE.csv) against the measured time
of every guided Prange run (minimum-overlap sampler) of Section 5.6, for the
matrix and the two-vector representations, and of every naive Prange run when
it was run at that length (n <= 124), distinguishing successful runs
(the repaired codeword equals vQ) from failed ones. All the failed runs reached
the time limit, so their marker is placed at the limit, which is a lower bound
on the time they would have needed.

The x axis stops slightly beyond the heaviest successful repair; runs with a
heavier error are counted in the printed summary.

Output in figures/: times_n{n}.{pdf,png}.
Usage: python3 plot_times_single.py --n 252   (run plot_estimated_vs_measured_times.py first for the caches)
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
FAIL_COLOR = '#eb6834'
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
    runs = runs[runs.n == N]
    limit = float(runs['time_limit_s'].max())
    algs = [a for a in ['naive_prange', 'guided_prange'] if a in set(runs.algorithm)]
    r = runs[runs.algorithm.isin(algs) & runs.outcome.isin(['correct', 'failed_time', 'wrong'])]
    eps_unique = int(est['Prange'].astype(float).idxmax())
    max_ok = int(r.loc[r.outcome == 'correct', 'eps'].max())
    EPS_MAX = min(eps_unique, 5 * math.ceil((max_ok + 3) / 5))
    beyond = r[r.eps > EPS_MAX]
    r = r[(r.eps >= 1) & (r.eps <= EPS_MAX)]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = np.arange(1, EPS_MAX + 1)
    for a in GENERIC:
        color, ls = GENERIC_STYLE[a]
        log2_ge = est.loc[xs, a].astype(float).values - 3 * np.log2(N - K)
        ax.plot(xs, (2.0 ** log2_ge) * t_ge, ls, color=color, linewidth=1.6, label=GENERIC_LABELS[a])
    if 'naive_prange' in algs:
        nv = r[r.algorithm == 'naive_prange']
        ok, bad = nv[nv.outcome == 'correct'], nv[nv.outcome != 'correct']
        ax.scatter(ok['eps'], ok['t_repair_s'], s=22, marker=NAIVE_MARKER, color=NAIVE_COLOR, alpha=0.6,
                   label=f'Naive Prange, successful ({len(ok)})')
        ax.scatter(bad['eps'], np.minimum(bad['t_repair_s'], limit), s=26, marker=NAIVE_MARKER, facecolors='none',
                   edgecolors=FAIL_COLOR, linewidths=1.1, label=f'Naive Prange, failed ({len(bad)})')
    g = r[r.algorithm == 'guided_prange']
    for rep in ['monomial_based', 'list_based']:
        ok = g[(g.representation == rep) & (g.outcome == 'correct')]
        bad = g[(g.representation == rep) & (g.outcome != 'correct')]
        ax.scatter(ok['eps'], ok['t_repair_s'], s=22, marker=REP_MARKERS[rep], color=REP_COLORS[rep], alpha=0.85,
                   label=f'Guided Prange, {REP_NAMES[rep]}, successful ({len(ok)})')
        ax.scatter(bad['eps'], np.minimum(bad['t_repair_s'], limit), s=26, marker=REP_MARKERS[rep],
                   facecolors='none', edgecolors=FAIL_COLOR, linewidths=1.1,
                   label=f'Guided Prange, {REP_NAMES[rep]}, failed ({len(bad)})')
    ax.axhline(limit, color='#c0392b', linestyle=':', linewidth=1)
    ax.text(1, limit * 3, f'time limit ({limit:.0f} s)', fontsize=8, color='#c0392b')
    ax.set_yscale('log')
    ax.set_xlim(0, EPS_MAX)
    ax.set_xlabel(r'error weight $\varepsilon$ of the induced SDP instance')
    ax.set_ylabel('time (seconds)')
    ax.set_title(rf'Repair time at $(n,k,q)=({N},{K},{Q})$', fontsize=10)
    ax.legend(fontsize=7.5, loc='upper left')
    fig.tight_layout()
    save(fig, FIG, f'times_n{N}')
    print(f"n = {N}: t_GE = {t_ge:.2e} s; x axis up to eps = {EPS_MAX}; {len(r)} runs plotted; "
          f"{len(beyond)} runs with eps > {EPS_MAX} not shown "
          f"({beyond.groupby(['algorithm', 'outcome']).size().to_dict()})")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=252)
    main(ap.parse_args().n)
