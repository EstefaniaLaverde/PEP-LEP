"""
analyze_less_recoveries.py  (code/experiments/5_7_less_recoveries/)

Section 5.7: recoveries of equivalent pairs at LESS-I, (n, k, q) =
(252, 126, 127), guided Prange (both samplers). Data: the n = 252 runs of the 5.6 sweep
(../5_6_measured_repair/results/repair_5_6*.csv), plus, optionally, extra runs made with
    sage -python ../5_6_measured_repair/run_repair_comparison.py --preset 5.7
(more seeds or a longer time limit) in results/repair_5_7*.csv.

Outputs in figures/:
  less_recoveries.tex/.csv  per (channel, representation): attempted runs, recovered vQ,
                            false positives, failures by cause, median and range of trials
                            and of repair time (successes)
  less_failure_causes.csv   one row per unsuccessful run with its cause:
                              r_v > r_max          the radius was too small for the tree model
                              eps > tau            the Prange radius cannot contain the error
                              B missed errors      u < eps and the time limit was reached
                              time limit           everything else that hit the limit

Usage: python3 analyze_less_recoveries.py
"""
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import pandas as pd  # noqa: E402

from plot_style import read_csvs, save_table  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')


def cause(r):
    if r.outcome in ('correct', 'wrong'):
        return ''
    if r.eps > r.tau:
        return 'eps > tau'
    if r.r_v > r.r_max:
        return 'r_v > r_max'
    if r.u < r.eps and r.outcome == 'failed_time':
        return 'B missed errors'
    return 'time limit' if r.outcome == 'failed_time' else r.outcome


def main():
    # Section 5.7 uses the n = 252 (LESS-I) runs of the 5.6 sweep, plus the dedicated
    # --preset 5.7 runs (more seeds / longer limit) if any were made.
    import glob
    import pandas as pd
    parts = [read_csvs(os.path.join(_THIS_DIR, '..', '5_6_measured_repair', 'results', 'repair_5_6*.csv'))]
    if glob.glob(os.path.join(_THIS_DIR, 'results', 'repair_5_7*.csv')):
        parts.append(read_csvs(os.path.join(_THIS_DIR, 'results', 'repair_5_7*.csv')))
    df = pd.concat(parts, ignore_index=True)
    df = df[df['n'] == 252].drop_duplicates(subset=['n', 'q', 'channel', 'representation', 'seed', 'algorithm'],
                                           keep='last')
    df = df[df.algorithm.isin(['guided_prange', 'weighted_prange'])].copy()
    df['cause'] = [cause(r) for r in df.itertuples()]
    df['trials'] = pd.to_numeric(df['trials'], errors='coerce')

    def summarize(g):
        ok = g[g.outcome == 'correct']
        out = {
            'attempted': len(g), 'recovered_vQ': len(ok), 'false_positives': int((g.outcome == 'wrong').sum()),
            'median_trials': ok['trials'].median(), 'min_trials': ok['trials'].min(), 'max_trials': ok['trials'].max(),
            'median_time_s': ok['t_repair_s'].median(), 'min_time_s': ok['t_repair_s'].min(),
            'max_time_s': ok['t_repair_s'].max(),
        }
        for c in ['eps > tau', 'r_v > r_max', 'B missed errors', 'time limit']:
            out[f'fail: {c}'] = int((g.cause == c).sum())
        return pd.Series(out)

    table = df.groupby(['family', 'channel', 'representation', 'algorithm']).apply(summarize,
                                                                                 include_groups=False).reset_index()
    save_table(table, FIG, 'less_recoveries', float_format='%.3g')
    os.makedirs(FIG, exist_ok=True)
    df[df.cause != ''][['channel', 'representation', 'algorithm', 'seed', 'outcome', 'cause', 'r_v', 'r_max', 'eps', 'tau',
                        'nu', 'u', 'trials', 't_repair_s']].to_csv(os.path.join(FIG, 'less_failure_causes.csv'),
                                                                   index=False)
    print("Reminder for the text: a recovered pair is the input of the polynomial-time single-pair "
          "reconstruction of Budroni and Esser, which is not implemented here.")


if __name__ == '__main__':
    main()
