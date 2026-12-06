"""
analyze_rmax.py  (code/experiments/5_3_rmax_prediction/)

Section 5.3: accuracy of the posterior repair radius r_max. Reads the
measurement of ../instance_statistics (presets main and, if present,
small_q):
    results/<preset>_instances*.csv   one row per instance (r_v, mean_r_est, rmax_d<delta>)
    results/<preset>_rows*.csv        one row per active row (q_hat, erroneous)

Outputs in figures/:
  rmax_coverage.tex/.csv      coverage Pr[r(v) <= r_max] for every delta, overall and by
                              channel family, representation and n (target: >= 1 - delta)
  rmax_slack.tex/.csv         r_max - r(v) at DELTA_REPAIR: mean, median, fraction too small
                              (r_max < r(v): repair impossible) and fraction much too large
                              (r_max >= 2 r(v) + 5: wasted cost)
  rmax_coverage_vs_delta      coverage against the target 1 - delta, one curve per family/representation
  rmax_slack_hist             histogram of r_max - r(v) by representation
  rmax_mean_vs_true           posterior mean sum q_i against r(v)
  rmax_reliability            reliability diagram: observed error frequency vs predicted q_i (binned)

Usage: python3 analyze_rmax.py [--preset main]
"""
import argparse
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_style import (FAMILY_COLORS, FAMILY_LABELS, REP_COLORS, REP_LABELS,  # noqa: E402
                        keep_current_grid, read_csvs, save, save_table)

FIG = os.path.join(_THIS_DIR, 'figures')
STATS = os.path.join(_THIS_DIR, '..', 'instance_statistics', 'results')
DELTA_REPAIR = 0.05   # must match exp_common.DELTA_REPAIR


def delta_columns(df):
    cols = [c for c in df.columns if c.startswith('rmax_d')]
    return sorted(cols, key=lambda c: -float(c[len('rmax_d'):]))


def coverage_table(inst):
    cols = delta_columns(inst)
    rows = []
    groups = [('all', None)] + [(g, g) for g in ['family', 'representation', 'n']]
    for name, key in groups:
        parts = [('all', inst)] if key is None else list(inst.groupby(key))
        for val, sub in parts:
            rec = {'group': name, 'value': val, 'instances': len(sub)}
            for c in cols:
                d = float(c[len('rmax_d'):])
                rec[f'cov(1-d={1 - d:g})'] = (sub['r_v'] <= sub[c]).mean()
            rows.append(rec)
    return pd.DataFrame(rows)


def main(preset):
    inst = read_csvs(os.path.join(STATS, f'{preset}_instances*.csv'))
    inst = keep_current_grid(inst).drop_duplicates(subset=['n', 'q', 'w', 'channel', 'representation', 'seed'],
                                                   keep='last')
    rows = read_csvs(os.path.join(STATS, f'{preset}_rows*.csv'))
    rows = rows[rows['channel'].isin(set(inst['channel']))].drop_duplicates(
        subset=['n', 'q', 'w', 'channel', 'representation', 'seed', 'row'], keep='last')
    cols = delta_columns(inst)
    rcol = f'rmax_d{DELTA_REPAIR}'

    save_table(coverage_table(inst), FIG, f'rmax_coverage_{preset}', float_format='%.3f')

    # Slack at the delta used by the repair experiments
    inst['slack'] = inst[rcol] - inst['r_v']
    slack = inst.groupby(['family', 'representation', 'n']).apply(lambda g: pd.Series({
        'instances': len(g),
        'mean_r_v': g['r_v'].mean(),
        'mean_r_max': g[rcol].mean(),
        'mean_slack': g['slack'].mean(),
        'median_slack': g['slack'].median(),
        'frac_too_small': (g['slack'] < 0).mean(),
        'frac_much_too_large': (g[rcol] >= 2 * g['r_v'] + 5).mean(),
    }), include_groups=False).reset_index()
    save_table(slack, FIG, f'rmax_slack_{preset}')

    # Coverage vs target
    fig, ax = plt.subplots(figsize=(6, 4))
    targets = [1 - float(c[len('rmax_d'):]) for c in cols]
    ax.plot([0, 1], [0, 1], ':', color='#52514e', linewidth=1)
    for (fam, rep), sub in inst.groupby(['family', 'representation']):
        cov = [(sub['r_v'] <= sub[c]).mean() for c in cols]
        ax.plot(targets, cov, '-' if rep == 'monomial_based' else '--', marker='o', color=FAMILY_COLORS[fam],
                label=f'{FAMILY_LABELS[fam]}, {REP_LABELS[rep]}')
    ax.set_xlabel(r'target coverage $1-\delta$')
    ax.set_ylabel(r'observed $\Pr[r(v)\leq r_{\max}]$')
    ax.set_xlim(0.45, 1.01)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=7)
    save(fig, FIG, f'rmax_coverage_vs_delta_{preset}')

    # Slack histogram
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(inst['slack'].min() - 0.5, inst['slack'].max() + 1.5, 1)
    for rep in ['monomial_based', 'list_based']:
        ax.hist(inst.loc[inst.representation == rep, 'slack'], bins=bins, alpha=0.6, color=REP_COLORS[rep],
                label=REP_LABELS[rep])
    ax.axvline(0, color='#52514e', linestyle='--', linewidth=1)
    ax.set_xlabel(rf'$r_{{\max}} - r(v)$ at $\delta={DELTA_REPAIR}$')
    ax.set_ylabel('instances')
    ax.legend()
    save(fig, FIG, f'rmax_slack_hist_{preset}')

    # Posterior mean vs truth
    fig, ax = plt.subplots(figsize=(5, 5))
    for fam, sub in inst.groupby('family'):
        ax.scatter(sub['r_v'], sub['mean_r_est'], s=14, alpha=0.6, color=FAMILY_COLORS[fam], label=FAMILY_LABELS[fam])
    lim = max(inst['r_v'].max(), inst['mean_r_est'].max()) + 1
    ax.plot([0, lim], [0, lim], ':', color='#52514e')
    ax.set_xlabel('true $r(v)$')
    ax.set_ylabel(r'posterior mean $\sum_i \widehat q_i$')
    ax.legend(fontsize=7)
    save(fig, FIG, f'rmax_mean_vs_true_{preset}')

    # Reliability diagram of the per-row q_hat
    edges = np.array([0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0001])
    rows['bin'] = pd.cut(rows['q_hat'], edges, right=False)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ':', color='#52514e')
    rel_rows = []
    for rep, sub in rows.groupby('representation'):
        g = sub.groupby('bin', observed=True).agg(pred=('q_hat', 'mean'), obs=('erroneous', 'mean'),
                                                  count=('erroneous', 'size')).reset_index()
        g = g[g['count'] >= 20]
        ax.plot(g['pred'], g['obs'], marker='o', color=REP_COLORS[rep], label=REP_LABELS[rep])
        rel_rows.append(g.assign(representation=rep, bin=g['bin'].astype(str)))
    ax.set_xlabel(r'predicted $\widehat q_i$ (bin mean)')
    ax.set_ylabel('observed frequency of erroneous rows')
    ax.legend()
    save(fig, FIG, f'rmax_reliability_{preset}')
    save_table(pd.concat(rel_rows), FIG, f'rmax_reliability_{preset}', float_format='%.3f')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', default='main')
    main(ap.parse_args().preset)
