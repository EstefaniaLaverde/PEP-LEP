# 5.7 Recoveries of equivalent pairs at LESS-I

Run: `sage -python ../5_6_measured_repair/run_repair_comparison.py --preset 5.7` (n = 252, guided Prange with both samplers, 20 seeds, 1800 s limit). Results go to `results/` here. Before running, set `LESS_CHANNELS` in that script to the low-noise levels where 5.5 predicts a feasible repair.
Analysis: `python3 analyze_less_recoveries.py`: attempted and successful runs per noise level, false positives, median and range of trials and time, and the cause of every failure (eps > tau, r(v) > r_max, B missed errors, time limit).
