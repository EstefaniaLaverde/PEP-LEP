# Comparison of the repair step with generic ISD (CryptographicEstimators)

Data: `../instance_statistics` preset `main`, n = 252, (n, k, q) = (252, 126, 127), planted weight w = 103 (31 leakage instances, both representations, 10 trials).

Analysis: `python3 compare_isd_estimators.py` compares, for every repairable instance (eps <= tau = 2 r_max), the cost of the guided Prange repair (cost model of Section 5.4, `../common/cost_formulas.py`) with the cost of Prange, Lee-Brickell and Stern on a generic SD instance over F_q with the same (n, k, q) and error weight eps, as estimated by the CryptographicEstimators library (SDFqEstimator, web app https://estimators.crypto.tii.ae). Both are counted in bit operations, as on the web page: the estimator values are the library defaults, and the cost model (field operations) is converted with the same factor, log2(q) bit operations per field operation.

The comparison is restricted to eps below the peak of the estimated Prange cost (about d_GV): beyond it the SD instance has many solutions and the estimator gives the cost of finding any of them, while the repair needs the planted error.

The estimator values are cached in `figures/sdfq_estimator_costs.csv`; to recompute them (`--recompute`), install the library with `pip install git+https://github.com/Crypto-TII/CryptographicEstimators.git`.

Outputs in `figures/`: `isd_estimator_comparison.{pdf,png}`, `isd_estimator_table.{csv,tex}`, `sdfq_estimator_costs.csv`.

Reference: A. Esser, J. Verbel, F. Zweydinger, E. Bellini, "CryptographicEstimators: a Software Library for Cryptographic Hardness Estimation", AsiaCCS 2024.

## Estimated vs. measured times

`python3 plot_estimated_vs_measured_times.py` plots, for n = 64, 124 and 252 (k = n/2, q = 127), the measured repair time of every successful guided and naive Prange run of Section 5.6 against the weight eps of the prediction error, together with the time that Prange, Lee-Brickell and Stern would need on the same instance. The estimator's operation counts (field operations) are converted to seconds with the measured time of one Gaussian elimination on our machine, t_GE(n) = median of t_repair / trials over the successful guided and naive runs (`figures/calibration_t_GE.csv`). Outputs: `figures/estimated_vs_measured_times.{pdf,png}`, estimator cache `figures/sdfq_estimator_costs_by_n.csv`.

`python3 plot_times_single.py --n 252` (or `--n 124`) gives the single-panel version for one code length (k = n/2, q = 127): estimated Prange, Lee-Brickell and Stern times and the measured guided Prange runs for both representations, plus the naive Prange runs when they exist (n <= 124), with successful runs as filled markers and failed runs (all of them reached the 600 s time limit) as hollow orange markers placed at the limit. The x axis stops slightly beyond the heaviest successful repair; heavier runs are counted in the printed summary. Output: `figures/times_n{n}.{pdf,png}`.
