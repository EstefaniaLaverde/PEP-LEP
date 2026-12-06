# 5.6 Measured repair: guided Prange vs tree

`run_repair_comparison.py --preset 5.6`: n in {16, 32, 64, 124, 252}, q = 127, the 38 channels of `exp_common.ALL_CHANNELS`, both representations; guided Prange (minimum-overlap sampler and weighted sampler, eta = 0.1) for every n, naive Prange for n <= 124, the tree for n <= 64; 10 seeds for n <= 32 and 5 for n >= 64; time limit 60/120/300/600/600 s per algorithm. All algorithms get the same instance, the same r_max (delta = 0.05), tau = 2 r_max and the same time limit. Runs that cannot recover vQ (eps > tau for Prange, r(v) > r_max for the tree) are recorded as `infeasible` without running (use `--run-infeasible` to run them).

`python3 analyze_repair.py`: success rate and median time vs n, predicted vs observed trials (Proposition 4.8 at the true nu, u, eps), the summary table (with false positives), the tree's success split by r(v) <= r_max, and the per-configuration calibration of the success probability per trial.

Superseded: `tests/less_scale_repair_algorithm_comparison.py` and its notebooks (K_B = 143, old convention, n = 252 only).
