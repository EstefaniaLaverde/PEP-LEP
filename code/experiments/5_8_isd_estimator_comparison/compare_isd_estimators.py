"""
compare_isd_estimators.py  (code/experiments/5_8_isd_estimator_comparison/)

Compares the cost of the repair step with the cost of generic information
set decoding on the same syndrome decoding instance, at LESS-I,
(n, k, q) = (252, 126, 127), planted weight w = 103.

For every instance of ../instance_statistics (preset main, n = 252), the repair
step must solve an SDP instance with parameters (n, k, q) and error weight
eps = wt(e*) (the weight of the prediction error). We compare:

  generic ISD   Prange, Lee-Brickell and Stern for SD over F_q with weight eps,
                as estimated by the CryptographicEstimators library (SDFqEstimator,
                https://estimators.crypto.tii.ae), in bit operations, the default
                of the library and of the web page;
  our repair    naive, guided (minimum-overlap sampler) and weighted (eta = ETA)
                Prange repair, from ../common/cost_formulas (Section 5.4 model,
                (n-k)^3 field operations per iteration), converted to bit operations
                with the same factor as the library, log2(q) bit operations per field
                operation, that is, + log2(log2 q) bits.

Only repairable instances (eps <= tau = 2 r_max, delta = 0.05) are plotted,
as in Section 5.5. Instances with eps beyond the peak of the estimated
Prange cost (about d_GV) are excluded: there the SD instance has many
solutions and the estimator gives the cost of finding any of them, while the
repair needs the planted error.

The estimator values are cached in figures/sdfq_estimator_costs.csv, so the
figures can be regenerated without the library installed.

Outputs in figures/:
  isd_estimator_comparison      (a) log2 cost vs eps: estimator curves and our
                                repair per instance; (b) gain in bits of the
                                guided repair over the best generic algorithm
  isd_estimator_table           mean costs per leakage instance and representation
  sdfq_estimator_costs.csv      estimator cache, one row per eps

Usage: python3 compare_isd_estimators.py [--recompute]
Requires (only to recompute the cache):
  pip install git+https://github.com/Crypto-TII/CryptographicEstimators.git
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
from plot_style import REP_COLORS, REP_LABELS, read_csvs, save, save_table  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')
STATS = os.path.join(_THIS_DIR, '..', 'instance_statistics', 'results')
CACHE = os.path.join(FIG, 'sdfq_estimator_costs.csv')
N, K, Q, W = 252, 126, 127, 103
FIELD_TO_BITS = math.log2(math.log2(Q))   # bit operations per field operation, as in CryptographicEstimators
DELTA_REPAIR = 0.05
ETA = 0.1  # must match exp_common.ETA
GENERIC = ['Prange', 'LeeBrickell', 'Stern']
GENERIC_LABELS = {'Prange': 'Prange (estimator)', 'LeeBrickell': 'Lee-Brickell (estimator)', 'Stern': 'Stern (estimator)'}
GENERIC_STYLE = {'Prange': ('#9e9e9e', '-'), 'LeeBrickell': ('#eb6834', '-'), 'Stern': ('#c0392b', '-')}


def estimator_costs(eps_values, recompute):
    """log2 time (bit operations) of the generic algorithms for SD(N, K, Q, eps)."""
    cached = pd.read_csv(CACHE) if os.path.exists(CACHE) and not recompute else pd.DataFrame(columns=['eps'] + GENERIC)
    missing = sorted(set(int(e) for e in eps_values) - set(cached['eps'].astype(int)))
    if missing:
        from cryptographic_estimators.SDFqEstimator import SDFqEstimator
        rows = []
        for e in missing:
            if e == 0:
                # no error: a single linear system, as in our model
                base = cf.log2_gaussian_elimination(N, K) - cf.log2_p_invertible(Q, N - K) + FIELD_TO_BITS
                rows.append({'eps': 0, **{a: base for a in GENERIC}})
                continue
            est = SDFqEstimator(n=N, k=K, w=e, q=Q).estimate()
            rows.append({'eps': e, **{a: est[a]['estimate']['time'] for a in GENERIC}})
            print(f"eps = {e:3d}: " + ", ".join(f"{a} {rows[-1][a]:.1f}" for a in GENERIC))
        cached = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True).sort_values('eps')
        os.makedirs(FIG, exist_ok=True)
        cached.to_csv(CACHE, index=False)
    return cached.set_index('eps')


def main(recompute):
    df = read_csvs(os.path.join(STATS, 'main_instances_shard*.csv'))
    df = df[(df.n == N) & (df.q == Q) & (df.w == W)].copy()
    df['tau'] = 2 * df[f'rmax_d{DELTA_REPAIR}']
    df = df[df['eps'] <= df['tau']].copy()
    # an error of weight > n - k cannot be avoided by any information set: no ISD algorithm applies
    too_heavy = int((df['eps'] > N - K).sum())
    if too_heavy:
        print(f"{too_heavy} repairable instances with eps > n - k = {N - K} are excluded")
    df = df[df['eps'] <= N - K].copy()
    df['naive'] = [cf.log2_cost_naive(N, K, Q, e) + FIELD_TO_BITS for e in df['eps']]
    df['guided'] = [cf.log2_cost_guided(N, K, Q, nu, u, e) + FIELD_TO_BITS
                    for nu, u, e in zip(df['nu'], df['u'], df['eps'])]
    df['weighted'] = [cf.log2_cost_weighted(N, K, Q, nu, u, e, ETA) + FIELD_TO_BITS
                      for nu, u, e in zip(df['nu'], df['u'], df['eps'])]

    eps_max = int(df['eps'].max())
    est = estimator_costs(range(0, eps_max + 1), recompute)
    for a in GENERIC:
        df[a] = [est.loc[int(e), a] for e in df['eps']]
    # beyond the peak of the estimated Prange cost (about d_GV) an SD instance has many solutions and the
    # estimator returns the cost of finding any of them, while the repair needs the planted error: the
    # comparison is restricted to the unique-solution range eps <= EPS_UNIQUE
    eps_unique = int(est.loc[1:, 'Prange'].idxmax())
    beyond = int((df['eps'] > eps_unique).sum())
    if beyond:
        print(f"{beyond} instances with eps > {eps_unique} (several solutions expected) are excluded")
    df = df[df['eps'] <= eps_unique].copy()
    infinite = int((~np.isfinite(df['guided'])).sum())
    if infinite:
        print(f"{infinite} instances have infinite guided cost (the minimum-overlap sampler cannot avoid the error)")
    df['best_generic'] = df[GENERIC].min(axis=1)
    df['gain_guided'] = df['best_generic'] - df['guided']
    df['gain_weighted'] = df['best_generic'] - df['weighted']

    # table: mean (in log2 of the mean of 2^cost) per leakage instance and representation
    def log2_mean(s):
        return cf.log2_sum(list(s)) - math.log2(len(s))
    table = df.groupby(['family', 'channel', 'representation']).agg(
        trials=('eps', 'size'), mean_eps=('eps', 'mean'),
        **{a: (a, log2_mean) for a in GENERIC + ['naive', 'guided', 'weighted']}).reset_index()
    table['gain_guided_vs_best_generic'] = table[GENERIC].min(axis=1) - table['guided']
    save_table(table, FIG, 'isd_estimator_table', float_format='%.1f')

    # figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.arange(1, eps_unique + 1)
    for a in GENERIC:
        color, ls = GENERIC_STYLE[a]
        ax1.plot(xs, [est.loc[x, a] for x in xs], ls, color=color, linewidth=1.6, label=GENERIC_LABELS[a])
    ax1.plot(xs, [cf.log2_cost_naive(N, K, Q, x) + FIELD_TO_BITS for x in xs], ':', color='black', linewidth=1.2,
             label='Naive Prange (our model)')
    for rep, marker in [('monomial_based', 'o'), ('list_based', 's')]:
        sub = df[(df.representation == rep) & np.isfinite(df['guided'])]
        ax1.scatter(sub['eps'], sub['guided'], s=14, marker=marker, color=REP_COLORS[rep], alpha=0.75,
                    label=f'Guided Prange, {REP_LABELS[rep].lower()} repr.')
        ax2.scatter(sub['eps'], sub['gain_guided'], s=14, marker=marker, color=REP_COLORS[rep], alpha=0.75,
                    label=f'{REP_LABELS[rep]} representation')
    ax1.set_xlabel(r'error weight $\varepsilon$ of the induced SDP instance')
    ax1.set_ylabel(r'$\log_2$ cost (bit operations)')
    ax1.set_title(rf'(a) Repair cost at $(n,k,q)=({N},{K},{Q})$', fontsize=10)
    ax1.legend(fontsize=7, loc='upper left')
    ax2.axhline(0, color='#c0392b', linewidth=1, linestyle='--')
    ax2.set_xlabel(r'error weight $\varepsilon$ of the induced SDP instance')
    ax2.set_ylabel('gain in bits over the best generic ISD')
    ax2.set_title('(b) Guided Prange vs. best of Prange, Lee-Brickell, Stern', fontsize=10)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    save(fig, FIG, 'isd_estimator_comparison')

    fin = df[np.isfinite(df['gain_guided'])]
    print(f"{len(df)} instances compared, eps in [{int(df['eps'].min())}, {int(df['eps'].max())}], unique-solution range eps <= {eps_unique}")
    print(f"median gain of guided Prange over the best generic ISD: {fin['gain_guided'].median():.1f} bits "
          f"(min {fin['gain_guided'].min():.1f}, max {fin['gain_guided'].max():.1f})")
    for rep in ['monomial_based', 'list_based']:
        g = fin[fin.representation == rep]['gain_guided']
        print(f"  {REP_LABELS[rep]}: median {g.median():.1f} bits over {len(g)} instances")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--recompute', action='store_true')
    main(ap.parse_args().recompute)
