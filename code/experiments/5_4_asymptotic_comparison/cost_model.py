"""
cost_model.py  (code/experiments/5_4_asymptotic_comparison/)

Section 5.4: asymptotic comparison of naive Prange, guided Prange and the
structured tree, computed from the statistics measured on real instances
by ../instance_statistics/run_instance_statistics.py --preset main.

Step 1 (from the measurements, n in {64, 124, 252}): for every (channel,
representation, n), the fractions rho = eps/n, b = nu/n, mu = (eps - u)/n,
r_max/n (delta = DELTA_REPAIR) and the tree's list size L. The table
cost_fractions.tex shows whether they are constant in n; a least-squares
line in n is fitted for each of them and used to extrapolate.

Step 2 (expected cost vs n, R = 1/2, q = 127, n from 64 to 1024):
    naive   T = (n-k)^3 / (P_avoid(0, 0, eps) P_inv)
    guided  T = (n-k)^3 / (P_avoid^min(nu, u, eps) P_inv)          (Prop. 4.8)
    tree    T = (n-k) * sum_{h=0}^{r_max} C(t+1, h+1) L^h,  t = w(n)
with eps, nu, u, r_max from the fitted fractions and w(n) = round(1.1 d_GV(n)).
Also the "measured" points: the same formulas evaluated instance by
instance at the measured (eps, nu, u, r_max) and averaged (mean of costs,
i.e. log2 of the mean of 2^cost).

Step 3 (exponents vs noise level): naive H2(R) - (1-rho) H2(R/(1-rho)) and
guided (1-b) H2(R/(1-b)) - (1-b-mu) H2(R/(1-b-mu)), with the fractions
measured at the largest n.

Sanity check printed at start: naive == guided when nu = u = 0.

Outputs in figures/: cost_fractions.tex/.csv, cost_vs_n_<channel>.pdf (one panel
per representation), cost_vs_n.pdf (representative channels), exponent_vs_noise.pdf,
cost_points.csv (every computed value).

Usage: python3 cost_model.py [--channels sym_p0.01 asym_a0.005_b0.05 zA0_b0.05 zB0_a0.005]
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
from plot_style import (ALG_COLORS, ALG_LABELS, REP_LABELS, add_channel_axes, keep_current_grid,  # noqa: E402
                        read_csvs, save, save_table, subfamily_color, subfamily_label)

FIG = os.path.join(_THIS_DIR, 'figures')
STATS = os.path.join(_THIS_DIR, '..', 'instance_statistics', 'results')
DELTA_REPAIR = 0.05
ETA = 0.1   # must match exp_common.ETA
Q = 127
R = 0.5
N_FIT = [64, 124, 252]
N_EXTRAP = list(range(64, 1025, 16))
REPRESENTATIVE = ['sym_p0.01', 'asym_a0.005_b0.05', 'zA0_b0.05', 'zB0_a0.005']


def tree_budget(n, q):
    return max(20, math.ceil(0.8 * math.sqrt(n * (q - 1))))


def per_instance_costs(df):
    rcol = f'rmax_d{DELTA_REPAIR}'
    out = df.copy()
    out['log2_naive'] = [cf.log2_cost_naive(r.n, r.k, r.q, r.eps) for r in df.itertuples()]
    out['log2_guided'] = [cf.log2_cost_guided(r.n, r.k, r.q, r.nu, r.u, r.eps) for r in df.itertuples()]
    out['log2_weighted'] = [cf.log2_cost_weighted(r.n, r.k, r.q, r.nu, r.u, r.eps, ETA) for r in df.itertuples()]
    L_used = df['L_domain_mean'].where(df['L_domain_mean'].notna(), df['L_budget'])
    out['log2_tree'] = [cf.log2_cost_tree(n, k, t, rm, L) for n, k, t, rm, L in
                        zip(df['n'], df['k'], df['t_active'], df[rcol], L_used)]
    return out


def log2_mean(values):
    vals = [v for v in values if v != float('-inf')]
    if any(v == float('inf') for v in vals):
        return float('inf')
    return cf.log2_sum(vals) - math.log2(len(vals)) if vals else float('nan')


def fit_line(ns, ys):
    """Least-squares y = a + c n (falls back to a constant with a single n)."""
    if len(set(ns)) < 2:
        return float(np.mean(ys)), 0.0
    c, a = np.polyfit(ns, ys, 1)
    return a, c


def main(channels):
    # Sanity check (Proposition 4.8 with B empty)
    for eps in [0, 10, 40]:
        assert abs(cf.log2_cost_naive(252, 126, Q, eps) - cf.log2_cost_guided(252, 126, Q, 0, 0, eps)) < 1e-9
    print("sanity check: naive == guided at nu = u = 0 -> OK")

    df = read_csvs(os.path.join(STATS, 'main_instances*.csv'))
    df = keep_current_grid(df).drop_duplicates(subset=['n', 'q', 'w', 'channel', 'representation', 'seed'],
                                               keep='last')
    df = df[df['n'].isin(N_FIT) & (df['q'] == Q)].copy()
    rcol = f'rmax_d{DELTA_REPAIR}'
    df['rho'] = df['eps'] / df['n']
    df['b'] = df['nu'] / df['n']
    df['mu'] = (df['eps'] - df['u']) / df['n']
    df['rmax_frac'] = df[rcol] / df['n']
    df = per_instance_costs(df)

    # Step 1: fractions per n
    frac = df.groupby(['channel', 'family', 'alpha', 'beta', 'representation', 'n']).agg(
        instances=('rho', 'size'), rho=('rho', 'mean'), b=('b', 'mean'), mu=('mu', 'mean'),
        rmax_frac=('rmax_frac', 'mean'), L=('L_budget', 'mean'),
        log2_naive_meas=('log2_naive', log2_mean), log2_guided_meas=('log2_guided', log2_mean),
        log2_weighted_meas=('log2_weighted', log2_mean),
        log2_tree_meas=('log2_tree', log2_mean)).reset_index()
    save_table(frac, FIG, 'cost_fractions', float_format='%.3f')

    # Step 2: extrapolated cost vs n
    points = []
    for (ch, fam, rep), sub in frac.groupby(['channel', 'family', 'representation']):
        fits = {name: fit_line(sub['n'], sub[name]) for name in ['rho', 'b', 'mu', 'rmax_frac']}
        for n in N_EXTRAP:
            k = n // 2
            val = {name: max(0.0, a + c * n) for name, (a, c) in fits.items()}
            eps = round(val['rho'] * n)
            nu = round(val['b'] * n)
            u = max(0, min(nu, eps - round(val['mu'] * n)))
            rmax = round(val['rmax_frac'] * n)
            w = round(1.1 * cf.gilbert_varshamov_bound(n, k, Q))
            points.append({
                'channel': ch, 'family': fam, 'representation': rep, 'n': n, 'eps': eps, 'nu': nu, 'u': u,
                'r_max': rmax, 'w': w,
                'log2_naive': cf.log2_cost_naive(n, k, Q, eps),
                'log2_guided': cf.log2_cost_guided(n, k, Q, nu, u, eps),
                'log2_weighted': cf.log2_cost_weighted(n, k, Q, nu, u, eps, ETA),
                'log2_tree': cf.log2_cost_tree(n, k, w, rmax, tree_budget(n, Q)),
            })
    pts = pd.DataFrame(points)
    os.makedirs(FIG, exist_ok=True)
    pts.to_csv(os.path.join(FIG, 'cost_points.csv'), index=False)

    # Figure (a): representative channels
    chosen = [c for c in channels if c in set(pts['channel'])]
    if chosen:
        fig, axes = plt.subplots(len(chosen), 2, figsize=(10, 3.2 * len(chosen)), squeeze=False, sharex=True)
        for r, ch in enumerate(chosen):
            for c, rep in enumerate(['monomial_based', 'list_based']):
                ax = axes[r, c]
                sub = pts[(pts.channel == ch) & (pts.representation == rep)]
                meas = frac[(frac.channel == ch) & (frac.representation == rep)]
                for alg in ['naive_prange', 'guided_prange', 'weighted_prange', 'search_tree']:
                    col = {'naive_prange': 'log2_naive', 'guided_prange': 'log2_guided',
                           'weighted_prange': 'log2_weighted', 'search_tree': 'log2_tree'}[alg]
                    ax.plot(sub['n'], sub[col].clip(upper=600), color=ALG_COLORS[alg], label=ALG_LABELS[alg])
                    ax.scatter(meas['n'], meas[col + '_meas'].clip(upper=600), color=ALG_COLORS[alg], s=18)
                ax.axvline(252, color='#52514e', linestyle=':', linewidth=1)
                ax.set_title(f'{ch}, {REP_LABELS[rep]}', fontsize=9)
                ax.set_ylabel(r'$\log_2 T$')
                if r == len(chosen) - 1:
                    ax.set_xlabel('$n$')
        axes[0, 0].legend(fontsize=8)
        save(fig, FIG, 'cost_vs_n')

    # Figure (b): exponent vs noise, fractions at the largest measured n
    nmax = frac['n'].max()
    last = add_channel_axes(frac[frac['n'] == nmax])
    last['exp_naive'] = [cf.exponent_naive(R, r) for r in last['rho']]
    last['exp_guided'] = [cf.exponent_guided(R, b, m) for b, m in zip(last['b'], last['mu'])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, rep in zip(axes, ['monomial_based', 'list_based']):
        for subfam, sub in last[last.representation == rep].groupby('subfamily'):
            sub = sub.sort_values('x')
            ax.plot(sub['x'], sub['exp_naive'], ':', marker='o', color=subfamily_color(subfam))
            ax.plot(sub['x'], sub['exp_guided'], '-', marker='s', color=subfamily_color(subfam),
                    label=subfamily_label(subfam))
        ax.set_xscale('log')
        ax.set_xlabel('flip probability x (see legend)')
        ax.set_title(f'{REP_LABELS[rep]} (n = {nmax}); dotted: naive, solid: guided', fontsize=9)
    axes[0].set_ylabel('exponent per coordinate')
    axes[0].legend(fontsize=7)
    save(fig, FIG, 'exponent_vs_noise')
    save_table(last[['channel', 'family', 'alpha', 'beta', 'representation', 'rho', 'b', 'mu', 'exp_naive', 'exp_guided']],
               FIG, 'exponents', float_format='%.4f')
    if (last['b'] > 1 - R).any():
        print("WARNING: b = nu/n > 1 - R for some channels: the guided exponent formula does not apply "
              "there (h_min > 0); the finite-n costs above use the general Proposition 4.8 instead.")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--channels', nargs='+', default=REPRESENTATIVE)
    main(ap.parse_args().channels)
