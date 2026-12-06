# 5.4 Asymptotic comparison: naive Prange, guided Prange, tree

Data: `../instance_statistics` (preset `main`, n in {64, 124, 252} are used).
Analysis: `python3 cost_model.py` gives the fractions rho, b, mu, r_max/n per (channel, representation, n) (`cost_fractions.tex`, to check whether they are constant in n), the cost vs n for the three strategies extrapolated to n = 1024 from linear fits, with the per-instance measured costs as points (`cost_vs_n`), and the exponents vs noise level (`exponent_vs_noise`, `exponents.tex`). The sanity check naive = guided at nu = u = 0 runs first. The formulas are in `../common/cost_formulas.py` (self-test: `python3 cost_formulas.py`).

Note: with K_B = 1, B is the set of assigned columns of the active rows plus, for each active row, its best-scoring column when that differs from the assigned one, so nu is between w and w + r(v) roughly. At LESS-I this is close to n - k = 126 (w = 103), so B may slightly exceed n - k on noisy instances; Proposition 4.8 handles that case (h_min > 0) in the finite-n costs, but the asymptotic guided exponent only applies when b <= 1 - R, and the script warns otherwise.
