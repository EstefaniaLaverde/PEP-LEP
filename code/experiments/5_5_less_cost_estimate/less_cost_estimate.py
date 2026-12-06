"""
less_cost_estimate.py  (code/experiments/5_5_less_cost_estimate/)

Section 5.5: does the leakage make finding an equivalent pair cheaper than
the best attack without leakage, at LESS-I, (n, k, q) = (252, 126, 127)?

    T_leak(w) = T_ISD^(1)(w) + T_repair(w) / P_pair(w),   minimized over w.

  T_ISD^(1)(w)  Prange-level cost of finding one weight-w codeword of C
                (cost_formulas.log2_isd_one_codeword; 79.0 bits at w = 103).
  T_repair(w)   expected repair cost, naive Prange, guided Prange with the minimum-overlap
                sampler or with the weighted sampler (eta = ETA) (cost_formulas),
                evaluated instance by instance at the (eps, nu, u) measured by
                ../instance_statistics --preset less_weights (n = 252, every w),
                and averaged as an expectation (log2 of the mean of 2^cost).
                Only instances with eps <= tau = 2 r_max count as repairable;
                the fraction of repairable instances divides the cost.
  P_pair(w)     fraction of successful repairs that equal vQ, taken from the
                5.7 results when available (--p-pair-from-5-7), otherwise 1.

Both T_ISD^(1) and T_repair are counted in Gaussian-elimination-level units
(T_ISD^(1) without polynomial factor, as in the plan's reference table;
T_repair includes the (n-k)^3 of each trial, which makes the comparison
conservative for the leakage attack). Baselines: 2^120 (T_lower) and
2^122 (Budroni-Esser).

Outputs in figures/:
  less_cost_vs_noise    log2 T_leak (min over w) vs noise level, one panel per channel
                        family, curves for naive and guided and both representations,
                        horizontal lines at the baselines, crossover marked
  less_cost_table       for every noise level: optimal w, log2 T_ISD^(1), log2 T_repair,
                        log2 T_leak and gain in bits over T_lower
  less_cost_by_w.csv    every (channel, representation, w) value

Usage: python3 less_cost_estimate.py [--p-pair-from-5-7]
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
from plot_style import (REP_COLORS, REP_LABELS, add_channel_axes, read_csvs, save, save_table,  # noqa: E402
                        subfamily_label)

FIG = os.path.join(_THIS_DIR, 'figures')
STATS = os.path.join(_THIS_DIR, '..', 'instance_statistics', 'results')
RESULTS_5_7 = os.path.join(_THIS_DIR, '..', '5_7_less_recoveries', 'results')
N, K, Q = 252, 126, 127
DELTA_REPAIR = 0.05
ETA = 0.1   # must match exp_common.ETA
STRATEGY_STYLE = {'naive': ':', 'guided': '-', 'weighted': '--'}


def log2_mean(values):
    vals = [v for v in values if v != float('-inf')]
    if not vals:
        return float('inf')
    return cf.log2_sum(vals) - math.log2(len(vals))


def p_pair_table(enabled):
    if not enabled:
        return {}
    try:
        df = read_csvs(os.path.join(RESULTS_5_7, 'repair_5_7*.csv'))
    except FileNotFoundError:
        print("no 5.7 results yet: P_pair = 1")
        return {}
    ok = df[df.outcome.isin(['correct', 'wrong'])]
    return ok.groupby(['channel', 'representation'])['outcome'].apply(lambda s: (s == 'correct').mean()).to_dict()


def main(use_5_7):
    df = read_csvs(os.path.join(STATS, 'less_weights_instances*.csv'))
    df = add_channel_axes(df[(df.n == N) & (df.q == Q)])
    rcol = f'rmax_d{DELTA_REPAIR}'
    df['tau'] = 2 * df[rcol]
    df['repairable'] = df['eps'] <= df['tau']
    df['log2_naive'] = [cf.log2_cost_naive(N, K, Q, e) for e in df['eps']]
    df['log2_guided'] = [cf.log2_cost_guided(N, K, Q, nu, u, e) for nu, u, e in zip(df['nu'], df['u'], df['eps'])]
    df['log2_weighted'] = [cf.log2_cost_weighted(N, K, Q, nu, u, e, ETA)
                           for nu, u, e in zip(df['nu'], df['u'], df['eps'])]
    p_pair = p_pair_table(use_5_7)

    rows = []
    for (ch, fam, subfam, x, rep, w), sub in df.groupby(['channel', 'family', 'subfamily', 'x', 'representation', 'w']):
        frac_rep = sub['repairable'].mean()
        isd = cf.log2_isd_one_codeword(N, K, Q, w)
        pp = p_pair.get((ch, rep), 1.0)
        for strat in ['naive', 'guided', 'weighted']:
            rep_sub = sub[sub['repairable']]
            t_rep = log2_mean(rep_sub[f'log2_{strat}']) if len(rep_sub) else float('inf')
            # a non-repairable instance forces a new codeword v: divide by the repairable fraction
            t_rep_eff = t_rep - math.log2(frac_rep) if frac_rep > 0 else float('inf')
            t_leak = cf.log2_add(isd, t_rep_eff - math.log2(pp)) if pp > 0 else float('inf')
            rows.append({'channel': ch, 'family': fam, 'subfamily': subfam, 'x': x, 'representation': rep, 'w': w,
                         'strategy': strat, 'instances': len(sub), 'frac_repairable': frac_rep,
                         'mean_eps': sub['eps'].mean(), 'mean_nu': sub['nu'].mean(), 'mean_u': sub['u'].mean(),
                         'log2_T_ISD1': isd, 'log2_T_repair': t_rep_eff, 'P_pair': pp, 'log2_T_leak': t_leak})
    by_w = pd.DataFrame(rows)
    os.makedirs(FIG, exist_ok=True)
    by_w.to_csv(os.path.join(FIG, 'less_cost_by_w.csv'), index=False)

    by_w['log2_T_leak'] = by_w['log2_T_leak'].fillna(float('inf'))
    best = by_w.loc[by_w.groupby(['channel', 'representation', 'strategy'])['log2_T_leak'].idxmin()].copy()
    best['gain_bits_vs_T_lower'] = cf.BASELINE_LOG2['T_lower'] - best['log2_T_leak']
    save_table(best[['family', 'channel', 'representation', 'strategy', 'w', 'frac_repairable', 'log2_T_ISD1',
                     'log2_T_repair', 'log2_T_leak', 'gain_bits_vs_T_lower']].sort_values(
                         ['family', 'channel', 'representation', 'strategy']), FIG, 'less_cost_table',
               float_format='%.1f')

    order = ['symmetric'] + sorted(s for s in set(best.subfamily) if s.startswith('asymmetric')) + ['z_alpha0', 'z_beta0']
    panels = [s for s in order if s in set(best.subfamily)]
    ncols = 4
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), sharey=True, squeeze=False)
    crossings = []
    for ax, fam in zip(axes.flat, panels):
        for rep in ['monomial_based', 'list_based']:
            for strat in ['naive', 'guided', 'weighted']:
                sub = best[(best.subfamily == fam) & (best.representation == rep) & (best.strategy == strat)].sort_values('x')
                y = sub['log2_T_leak'].clip(upper=200)
                ax.plot(sub['x'], y, STRATEGY_STYLE[strat], marker='o', color=REP_COLORS[rep],
                        label=f'{REP_LABELS[rep]}, {strat}')
                # crossover with T_lower, by linear interpolation in log(x)
                xs, ys = np.log10(sub['x'].values), sub['log2_T_leak'].values - cf.BASELINE_LOG2['T_lower']
                for i in range(len(xs) - 1):
                    if np.isfinite(ys[i]) and np.isfinite(ys[i + 1]) and ys[i] < 0 <= ys[i + 1]:
                        xc = 10 ** (xs[i] + (xs[i + 1] - xs[i]) * (-ys[i]) / (ys[i + 1] - ys[i]))
                        ax.axvline(xc, color=REP_COLORS[rep], linestyle=STRATEGY_STYLE[strat], linewidth=0.8)
                        crossings.append({'curve': fam, 'representation': rep, 'strategy': strat, 'crossover_x': xc})
        for name, val in cf.BASELINE_LOG2.items():
            ax.axhline(val, color='#c0392b', linewidth=1, linestyle='--' if name == 'T_lower' else '-.')
        ax.set_xscale('log')
        ax.set_title(subfamily_label(fam), fontsize=9)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel(r'$\min_w \log_2 T_{\mathrm{leak}}(w)$')
    fig.supxlabel('flip probability x (see panel titles)', fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    axes[0, 0].legend(fontsize=7)
    save(fig, FIG, 'less_cost_vs_noise')
    if crossings:
        save_table(pd.DataFrame(crossings), FIG, 'less_cost_crossovers', float_format='%.4f')
    else:
        print("no crossover inside the measured noise range (every curve stays on one side of the baseline)")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--p-pair-from-5-7', action='store_true')
    main(ap.parse_args().p_pair_from_5_7)
