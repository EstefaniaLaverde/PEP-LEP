"""
plot_estimated_curves.py  (code/experiments/5_8_isd_estimator_comparison/)

Model-based (estimated) version of Figure times_n{n}: instead of measured
repair times, the expected time of the repair strategies is computed from the
cost model of the thesis as a function of the error weight eps, for k = n/2,
q = 127.

  generic ISD   Prange, Lee-Brickell, Stern (CryptographicEstimators, cache
                figures/sdfq_estimator_costs_by_n.csv);
  naive Prange  T_GE / (P_avoid(0, 0, eps) P_inv);
  guided Prange T_GE / (P_avoid^min(nu, u, eps) P_inv) (minimum-overlap sampler),
                with |B| = nu = round(b n) and a fraction m of the error
                coordinates outside B, u = (1 - m) eps (real-valued, binomials via lgamma), for several m.

All costs are converted into seconds with the measured time of one Gaussian
elimination (figures/calibration_t_GE.csv), as in plot_times_single.py.
The fractions b and m measured in the repair experiment (Section 5.6) are
printed and used to mark the curves that correspond to each representation.

Output in figures/: est_curves_n{n}.{pdf,png}.
Usage: python3 plot_estimated_curves.py --n 252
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

import cost_formulas as cf  # noqa: E402
from plot_style import read_csvs, save  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')
RESULTS_5_6 = os.path.join(_THIS_DIR, '..', '5_6_measured_repair', 'results')
Q = 127
GENERIC = ['Prange', 'LeeBrickell', 'Stern']
GENERIC_LABELS = {'Prange': 'Prange (estimated)', 'LeeBrickell': 'Lee-Brickell (estimated)', 'Stern': 'Stern (estimated)'}
GENERIC_STYLE = {'Prange': ('#9e9e9e', '-'), 'LeeBrickell': ('#7f7f7f', '--'), 'Stern': ('#3d3d3d', '-.')}
M_VALUES = [0.0, 0.05, 0.10, 0.20]
M_COLORS = ['#08306b', '#2171b5', '#6baed6', '#9ecae1']


def main(N):
    K = N // 2
    est = pd.read_csv(os.path.join(FIG, 'sdfq_estimator_costs_by_n.csv'))
    est = est[est.n == N].set_index('eps')
    t_ge = float(pd.read_csv(os.path.join(FIG, 'calibration_t_GE.csv')).set_index('n').loc[N, 't_GE_s'])
    ge = cf.log2_gaussian_elimination(N, K)
    runs = read_csvs(os.path.join(RESULTS_5_6, 'repair_5_6_shard*.csv'))
    g = runs[(runs.n == N) & (runs.algorithm == 'guided_prange') & (runs.eps > 0)].copy()
    g['m'] = (g.eps - g.u) / g.eps
    g['b'] = g.nu / g.n
    stats = g.groupby('representation')[['m', 'b']].mean()
    print(stats)
    b = float(g['b'].median())
    nu = round(b * N)
    eps_unique = int(est['Prange'].astype(float).idxmax())
    xs = np.arange(1, eps_unique + 1)
    secs = lambda log2_fieldops: (2.0 ** (np.asarray(log2_fieldops, dtype=float) - ge)) * t_ge

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for a in GENERIC:
        color, ls = GENERIC_STYLE[a]
        ax.plot(xs, secs(est.loc[xs, a].astype(float).values), ls, color=color, linewidth=1.6, label=GENERIC_LABELS[a])
    ax.plot(xs, secs([cf.log2_cost_naive(N, K, Q, e) for e in xs]), ':', color='black', linewidth=1.3,
            label='Naive Prange (model)')
    for m, c in zip(M_VALUES, M_COLORS):
        ys, xx = [], []
        for e in xs:
            u = (1 - m) * e
            if u > nu:
                continue
            v = cf.log2_cost_guided(N, K, Q, nu, u, e)
            if np.isfinite(v):
                xx.append(e); ys.append(v)
        ax.plot(xx, secs(ys), '-', color=c, linewidth=2.0, label=rf'Guided Prange (model), $m={m:.2f}$')
    ax.axhline(600, color='#c0392b', linestyle=':', linewidth=1)
    ax.text(1, 600 * 3, 'time limit of the experiments (600 s)', fontsize=8, color='#c0392b')
    ax.set_yscale('log')
    ax.set_xlim(0, eps_unique)
    ax.set_xlabel(r'error weight $\varepsilon$ of the induced SDP instance')
    ax.set_ylabel('estimated time (seconds)')
    mm = stats['m']
    ax.set_title(rf'Estimated repair time at $(n,k,q)=({N},{K},{Q})$, $|B|={nu}$', fontsize=10)
    note = (f"measured mean m: matrix {mm.get('monomial_based', float('nan')):.2f}, "
            f"two-vector {mm.get('list_based', float('nan')):.2f}")
    ax.legend(fontsize=7.5, loc='upper left', title=note, title_fontsize=7.5)
    fig.tight_layout()
    save(fig, FIG, f'est_curves_n{N}')
    for m in M_VALUES:
        lim = [e for e in xs if (1 - m) * e <= nu and np.isfinite(cf.log2_cost_guided(N, K, Q, nu, (1 - m) * e, e))
               and secs([cf.log2_cost_guided(N, K, Q, nu, (1 - m) * e, e)])[0] <= 600]
        print(f"  m={m}: guided below 600 s up to eps={max(lim) if lim else None}")
    for a in GENERIC:
        lim = [e for e in xs if secs([est.loc[e, a]])[0] <= 600]
        print(f"  {a}: below 600 s up to eps={max(lim)}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=252)
    main(ap.parse_args().n)
