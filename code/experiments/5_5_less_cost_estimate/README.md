# 5.5 Estimated cost at LESS-I vs the no-leakage baseline

Data: `../instance_statistics` preset `less_weights` (n = 252, w in {94, 96, ..., 126}, the finer noise grid `FINE_CHANNELS`, both representations, 5 seeds; no generator matrix is built and the approximation is reused across w).
Analysis: `python3 less_cost_estimate.py [--p-pair-from-5-7]` computes T_leak(w) = T_ISD^(1)(w) + T_repair(w) / P_pair(w) for naive and guided Prange, minimizes over w, and plots it against the noise level with the baselines 2^120 (T_lower) and 2^122 (Budroni-Esser); crossovers are interpolated and saved in `less_cost_crossovers.tex`. P_pair is 1 unless the 5.7 results are available. The T_ISD^(1) values reproduce the plan's reference table (79.0 bits at w = 103).
