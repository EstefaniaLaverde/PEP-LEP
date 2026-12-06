"""
plot_estimated_vs_measured_times.py  (code/experiments/5_8_isd_estimator_comparison/)

Measured repair times (Section 5.6) against the times that generic ISD would
need on the same syndrome decoding instances, estimated with the
CryptographicEstimators library (SDFqEstimator: Prange, Lee-Brickell, Stern).

The estimator returns a number of operations, not a time. It is converted to
seconds with the speed of our own implementation on the same machine:

    t_GE(n)        median time of one Prange-type iteration (one Gaussian
                   elimination of size n - k) over the successful guided and
                   naive Prange runs of length n, measured as t_repair / trials;
    time_alg(eps)  = 2^(log2 field operations of alg at eps) / (n - k)^3 * t_GE(n),

that is, the estimated number of field operations expressed in Gaussian
eliminations and multiplied by the measured time of one elimination.

For each code length n in N_VALUES (k = n/2, q = 127) the figure shows, against
the weight eps of the prediction error, the measured repair time of every
successful run of the guided Prange algorithm (minimum-overlap sampler) and of
the naive Prange algorithm, and the estimated time of the three generic
algorithms, restricted to the unique-solution range (eps below the peak of the
estimated Prange cost) and to the instances with eps >= 1.

Outputs in figures/: estimated_vs_measured_times.{pdf,png}, calibration_t_GE.csv,
sdfq_estimator_costs_by_n.csv (estimator cache, field operations).

Usage: python3 plot_estimated_vs_measured_times.py [--recompute]
"""
import argparse
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_style import REP_COLORS, REP_LABELS, read_csvs, save  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')
RESULTS_5_6 = os.path.join(_THIS_DIR, '..', '5_6_measured_repair', 'results')
CACHE = os.path.join(FIG, 'sdfq_estimator_costs_by_n.csv')
Q = 127
N_VALUES = [64, 124, 252]
GENERIC = ['Prange', 'LeeBrickell', 'Stern']
GENERIC_LABELS = {'Prange': 'Prange (estimated)', 'LeeBrickell': 'Lee-Brickell (estimated)', 'Stern': 'Stern (estimated)'}
GENERIC_STYLE = {'Prange': '#9e9e9e', 'LeeBrickell': '#eb6834', 'Stern': '#c0392b'}


def estimator_costs(recompute):
    cached = pd.read_csv(CACHE) if os.path.exists(CACHE) and not recompute else pd.DataFrame(columns=['n', 'eps'] + GENERIC)
    have = set(zip(cached['n'].astype(int), cached['eps'].astype(int)))
    rows = []
    for n in N_VALUES:
        k = n // 2
        for e in range(1, n - k + 1):
            if (n, e) in have:
                continue
            from cryptographic_estimators.SDFqEstimator import SDFqEstimator
            est = SDFqEstimator(n=n, k=k, w=e, q=Q, bit_complexities=False).estimate()
            rows.append({'n': n, 'eps': e, **{a: est[a]['estimate']['time'] for a in GENERIC}})
    if rows:
        cached = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True).sort_values(['n', 'eps'])
        os.makedirs(FIG, exist_ok=True)
        cached.to_csv(CACHE, index=False)
    return cached


def main(recompute):
    runs = read_csvs(os.path.join(RESULTS_5_6, 'repair_5_6_shard*.csv'))
    runs = runs[runs.n.isin(N_VALUES)].copy()
    runs['trials'] = pd.to_numeric(runs['trials'], errors='coerce')
    ok = runs[(runs.outcome == 'correct') & runs.algorithm.isin(['guided_prange', 'naive_prange'])
              & (runs.trials >= 1)].copy()
    ok['t_per_trial'] = ok['t_repair_s'] / ok['trials']
    calib = ok.groupby('n')['t_per_trial'].median().rename('t_GE_s').reset_index()
    os.makedirs(FIG, exist_ok=True)
    calib.to_csv(os.path.join(FIG, 'calibration_t_GE.csv'), index=False)
    print(calib.to_string(index=False))

    est = estimator_costs(recompute)
    fig, axes = plt.subplots(1, len(N_VALUES), figsize=(4.6 * len(N_VALUES), 4.0), squeeze=False)
    for ax, n in zip(axes[0], N_VALUES):
        k = n // 2
        t_ge = float(calib.loc[calib.n == n, 't_GE_s'].iloc[0])
        e_n = est[est.n == n].set_index('eps')
        eps_unique = int(e_n['Prange'].astype(float).idxmax())
        xs = np.arange(1, eps_unique + 1)
        for a in GENERIC:
            log2_ge = e_n.loc[xs, a].astype(float).values - 3 * np.log2(n - k)
            ax.plot(xs, (2.0 ** log2_ge) * t_ge, color=GENERIC_STYLE[a], linewidth=1.6, label=GENERIC_LABELS[a])
        sub = ok[(ok.n == n) & (ok.eps >= 1) & (ok.eps <= eps_unique)]
        naive = sub[sub.algorithm == 'naive_prange']
        if len(naive):
            ax.scatter(naive['eps'], naive['t_repair_s'], s=14, marker='x', color='black', alpha=0.6,
                       label='Naive Prange (measured)')
        for rep, marker in [('monomial_based', 'o'), ('list_based', 's')]:
            g = sub[(sub.algorithm == 'guided_prange') & (sub.representation == rep)]
            ax.scatter(g['eps'], g['t_repair_s'], s=16, marker=marker, color=REP_COLORS[rep], alpha=0.8,
                       label=f'Guided Prange, {REP_LABELS[rep].lower()} (measured)')
        limit = float(runs.loc[runs.n == n, 'time_limit_s'].max())
        ax.axhline(limit, color='#c0392b', linestyle='--', linewidth=0.9)
        ax.text(1, limit * 1.6, f'time limit {limit:.0f} s', fontsize=7, color='#c0392b')
        ax.set_yscale('log')
        ax.set_xlabel(r'error weight $\varepsilon$ of the induced SDP instance')
        ax.set_title(rf'$n={n}$, $k={k}$, $q={Q}$', fontsize=10)
        print(f"n = {n}: t_GE = {t_ge:.2e} s, {len(sub)} successful runs plotted, eps <= {eps_unique}")
    axes[0, 0].set_ylabel('time (seconds)')
    axes[0, 0].legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    save(fig, FIG, 'estimated_vs_measured_times')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--recompute', action='store_true')
    main(ap.parse_args().recompute)
