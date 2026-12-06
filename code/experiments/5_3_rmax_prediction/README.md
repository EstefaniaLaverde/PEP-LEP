# 5.3 Accuracy of the r_max prediction

Data: `../instance_statistics` (preset `main`: n in {32, 64, 124, 252}, q = 127, the 38 channels, both representations, 10 seeds; optional preset `small_q` with q = 11).
Analysis: `python3 analyze_rmax.py --preset main` gives the coverage table for every delta (overall and by family, representation, n), the slack r_max - r(v) at delta = 0.05 (fraction too small, fraction much too large), the coverage-vs-target figure, the slack histogram, the posterior mean vs r(v), and the reliability diagram of the per-row q_i.

The old experiment (`strategies/06_*/run_rmax_posterior_experiment.py`, CSV of Sep 1) is outdated: old alpha/beta convention, matrix representation only, no per-row data.
