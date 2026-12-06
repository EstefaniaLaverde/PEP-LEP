"""
analyze_repair.py  (code/experiments/5_6_measured_repair/)

Section 5.6: measured repair, guided Prange vs structured tree (naive
Prange as reference), from results/repair_5_6*.csv (run_repair_comparison.py).

Outputs in figures/:
  repair_success_time_vs_n   success rate (top) and median repair time of successful
                             runs (bottom, log scale) vs n, per algorithm; one column per
                             representation
  repair_pred_vs_obs_trials  predicted expected trials (Prop. 4.8 at the true nu, u, eps,
                             times the invertibility heuristic) vs observed trials, per run,
                             for both Prange variants (successful runs only)
  repair_summary.tex/.csv    per (n, channel, representation, algorithm): runs, correct,
                             wrong (false positives), infeasible, failed (time/limit/exhausted),
                             median and IQR of repair time, median trials / states
  repair_tree_vs_rmax.tex    search tree: success rate split by r(v) <= r_max
  repair_trials_calibration.tex  per configuration: mean predicted success probability per trial
                             vs observed (successes / total trials), the validation of 5.4/5.5

Usage: python3 analyze_repair.py
"""
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_style import ALG_COLORS, ALG_LABELS, REP_LABELS, read_csvs, save, save_table  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')


def iqr(s):
    return s.quantile(0.75) - s.quantile(0.25) if len(s) else np.nan


def main():
    df = read_csvs(os.path.join(_THIS_DIR, 'results', 'repair_5_6*.csv'))
    # an interrupted unsharded run and the sharded runs can contain the same run twice
    df = df.drop_duplicates(subset=['n', 'q', 'channel', 'representation', 'seed', 'algorithm'], keep='last')
    df['success'] = (df['outcome'] == 'correct').astype(int)
    df['failed'] = df['outcome'].str.startswith('failed').astype(int)

    summary = df.groupby(['n', 'channel', 'representation', 'algorithm']).apply(lambda g: pd.Series({
        'runs': len(g), 'correct': (g.outcome == 'correct').sum(), 'wrong': (g.outcome == 'wrong').sum(),
        'infeasible': (g.outcome == 'infeasible').sum(), 'failed_time': (g.outcome == 'failed_time').sum(),
        'failed_other': g.outcome.isin(['failed_trials', 'failed_limit', 'failed_exhausted']).sum(),
        'median_t_repair_s': g.loc[g.success == 1, 't_repair_s'].median(),
        'iqr_t_repair_s': iqr(g.loc[g.success == 1, 't_repair_s']),
        'median_trials': pd.to_numeric(g.loc[g.success == 1, 'trials'], errors='coerce').median(),
        'median_states': pd.to_numeric(g.loc[g.success == 1, 'visited'], errors='coerce').median(),
    }), include_groups=False).reset_index()
    save_table(summary, FIG, 'repair_summary', float_format='%.3g')

    # Success rate and time vs n
    reps = ['monomial_based', 'list_based']
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for c, rep in enumerate(reps):
        sub = df[df.representation == rep]
        for alg, g in sub.groupby('algorithm'):
            rate = g.groupby('n')['success'].mean()
            axes[0, c].plot(rate.index, rate.values, marker='o', color=ALG_COLORS[alg], label=ALG_LABELS[alg])
            med = g[g.success == 1].groupby('n')['t_repair_s'].median()
            axes[1, c].plot(med.index, med.values, marker='o', color=ALG_COLORS[alg])
        axes[0, c].set_title(REP_LABELS[rep], fontsize=9)
        axes[0, c].set_ylim(-0.02, 1.02)
        axes[1, c].set_yscale('log')
        axes[1, c].set_xscale('log', base=2)
        axes[1, c].set_xlabel('$n$')
    axes[0, 0].set_ylabel('success rate (recovered $vQ$)')
    axes[1, 0].set_ylabel('median repair time of successes (s)')
    axes[0, 0].legend(fontsize=8)
    save(fig, FIG, 'repair_success_time_vs_n')

    # Predicted vs observed trials (successful Prange runs)
    pr = df[df.algorithm.isin(['guided_prange', 'weighted_prange', 'naive_prange']) & (df.success == 1)].copy()
    pr['trials'] = pd.to_numeric(pr['trials'], errors='coerce')
    pr['expected_trials_pred'] = pd.to_numeric(pr['expected_trials_pred'], errors='coerce')
    if len(pr):
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for alg, g in pr.groupby('algorithm'):
            ax.scatter(g['expected_trials_pred'], g['trials'], s=12, alpha=0.6, color=ALG_COLORS[alg],
                       label=ALG_LABELS[alg])
        lo = max(1, min(pr['expected_trials_pred'].min(), pr['trials'].min()))
        hi = max(pr['expected_trials_pred'].max(), pr['trials'].max())
        ax.plot([lo, hi], [lo, hi], ':', color='#52514e')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'predicted expected trials $1/P$')
        ax.set_ylabel('observed trials')
        ax.legend(fontsize=8)
        save(fig, FIG, 'repair_pred_vs_obs_trials')

    # Calibration per configuration: successes / total trials vs mean predicted probability
    runs = df[df.algorithm.isin(['guided_prange', 'weighted_prange', 'naive_prange']) & (df.outcome != 'infeasible')].copy()
    runs['trials'] = pd.to_numeric(runs['trials'], errors='coerce')
    runs['p_pred'] = 2.0 ** pd.to_numeric(runs['log2_p_trial_pred'], errors='coerce')
    cal = runs.groupby(['n', 'channel', 'representation', 'algorithm']).apply(lambda g: pd.Series({
        'runs': len(g), 'successes': int(g.success.sum()), 'total_trials': g['trials'].sum(),
        'p_obs_per_trial': g.success.sum() / g['trials'].sum() if g['trials'].sum() > 0 else np.nan,
        'p_pred_per_trial_mean': g['p_pred'].mean(),
    }), include_groups=False).reset_index()
    save_table(cal, FIG, 'repair_trials_calibration', float_format='%.3g')

    # Tree: success vs r(v) <= r_max
    tree = df[df.algorithm == 'search_tree']
    if len(tree):
        tv = tree.groupby(['n', 'representation', 'rv_le_rmax']).agg(
            runs=('success', 'size'), success_rate=('success', 'mean')).reset_index()
        save_table(tv, FIG, 'repair_tree_vs_rmax', float_format='%.3f')

    print(f"false positives (outcome 'wrong'): {(df.outcome == 'wrong').sum()} of {len(df)} runs")


if __name__ == '__main__':
    main()
