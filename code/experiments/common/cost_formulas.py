"""
cost_formulas.py  (code/experiments/common/)

Sage-free cost model of Sections 5.4 and 5.5 (all quantities in log2,
computed with math.lgamma so that nothing overflows). Used by
5_4_asymptotic_comparison/cost_model.py and
5_5_less_cost_estimate/less_cost_estimate.py.

Notation (Section 4.4.5.6): n length, k dimension, eps = wt(e*), nu = |B|,
u = |B cap Supp(e*)|; R = k/n; rho = eps/n, b = nu/n, mu = (eps - u)/n.
"""
import math

LOG2 = math.log(2)


def log2_binom(a, b):
    """log2 C(a, b) for real a >= b >= 0 (lgamma), -inf when the coefficient is zero."""
    if b < 0 or a < 0 or b > a:
        return float('-inf')
    return (math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)) / LOG2


def log2_add(x, y):
    """log2(2^x + 2^y)."""
    if x == float('-inf'):
        return y
    if y == float('-inf'):
        return x
    if x == float('inf') or y == float('inf'):
        return float('inf')
    m = max(x, y)
    return m + math.log2(2 ** (x - m) + 2 ** (y - m))


def log2_sum(values):
    out = float('-inf')
    for v in values:
        out = log2_add(out, v)
    return out


def h2(x):
    """Binary entropy."""
    if x <= 0 or x >= 1:
        return 0.0
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)


def log2_p_invertible(q, m):
    """log2 prod_{l=1}^{m} (1 - q^{-l}) (random-matrix heuristic)."""
    return sum(math.log2(1.0 - float(q) ** (-l)) for l in range(1, int(m) + 1))


def log2_p_avoid_min_overlap(n, k, nu, u, eps):
    """Proposition 4.8 (minimum-overlap sampler); nu = u = 0 is the naive Prange value."""
    h_min = max(0, k + nu - n)
    return (log2_binom(nu - u, h_min) - log2_binom(nu, h_min)
            + log2_binom(n - nu - eps + u, k - h_min) - log2_binom(n - nu, k - h_min))


def log2_p_avoid_weighted(n, k, nu, u, eps, eta):
    """Proposition 4.9 (weighted sampler, penalty eta on B); eta = 1 is the naive Prange value."""
    num = [log2_binom(nu - u, h) + log2_binom(n - nu - eps + u, k - h) + h * math.log2(eta) for h in range(k + 1)]
    den = [log2_binom(nu, h) + log2_binom(n - nu, k - h) + h * math.log2(eta) for h in range(k + 1)]
    return log2_sum(num) - log2_sum(den)


def log2_gaussian_elimination(n, k):
    """Cost of one Prange trial: solving an (n-k) x (n-k) system, (n-k)^3 field operations."""
    return 3 * math.log2(max(n - k, 1))


def log2_cost_naive(n, k, q, eps):
    """T_naive = T_GE / (P_avoid(0, 0, eps) * P_inv)."""
    return log2_gaussian_elimination(n, k) - log2_p_avoid_min_overlap(n, k, 0, 0, eps) - log2_p_invertible(q, n - k)


def log2_cost_guided(n, k, q, nu, u, eps):
    """T_guided = T_GE / (P_avoid^min(nu, u, eps) * P_inv)."""
    return (log2_gaussian_elimination(n, k) - log2_p_avoid_min_overlap(n, k, nu, u, eps)
            - log2_p_invertible(q, n - k))


def log2_cost_weighted(n, k, q, nu, u, eps, eta):
    """T_weighted = T_GE / (P_avoid^w(nu, u, eps; eta) * P_inv)."""
    return (log2_gaussian_elimination(n, k) - log2_p_avoid_weighted(n, k, nu, u, eps, eta)
            - log2_p_invertible(q, n - k))


def log2_tree_states(t, r_max, L):
    """Number of states of the structured decoder, sum_{h=0}^{r_max} C(t+1, h+1) L^h."""
    return log2_sum(log2_binom(t + 1, h + 1) + h * math.log2(L) for h in range(0, int(r_max) + 1))


def log2_cost_tree(n, k, t, r_max, L):
    """States times the cost of one state (a residual update of length n - k)."""
    return log2_tree_states(t, r_max, L) + math.log2(max(n - k, 1))


def exponent_naive(R, rho):
    """Asymptotic exponent (per n) of the naive Prange repair."""
    if rho >= 1 - R:
        return float('inf')
    return h2(R) - (1 - rho) * h2(R / (1 - rho))


def exponent_guided(R, b, mu):
    """Asymptotic exponent (per n) of the guided Prange repair, valid for b <= 1 - R."""
    if b > 1 - R:
        return float('nan')
    if 1 - b - mu <= R:
        return float('inf')
    return (1 - b) * h2(R / (1 - b)) - (1 - b - mu) * h2(R / (1 - b - mu))


# ---------------------------------------------------------------------------
# Section 5.5: cost of finding one codeword of weight w in C, and baselines
# ---------------------------------------------------------------------------

BASELINE_LOG2 = {'T_lower': 120.0, 'Budroni-Esser': 122.0}   # LESS-I, no leakage (literature values)


def log2_num_codewords(n, k, q, w):
    """log2 N_w = log2( C(n, w) (q-1)^w / q^(n-k) ), expected number of weight-w codewords."""
    return log2_binom(n, w) + w * math.log2(q - 1) - (n - k) * math.log2(q)


def log2_isd_one_codeword(n, k, q, w):
    """
    Prange-level cost (number of iterations, no polynomial factor) of
    finding one codeword of weight w: (1 / N_w) C(n, w) / C(n - k, w),
    as in the experiments plan (log2 = 79.0 at (252, 126, 127), w = 103).
    """
    return -log2_num_codewords(n, k, q, w) + log2_binom(n, w) - log2_binom(n - k, w)


def gilbert_varshamov_bound(n, k, q):
    """Same definition as exp_common (copied to keep this module Sage-free)."""
    capacity = q ** (n - k)
    cumulative = 0
    d = 1
    while True:
        if cumulative >= capacity:
            return d - 1
        cumulative += math.comb(n - 1, d - 1) * (q - 1) ** (d - 1)
        d += 1
        if d > n + 1:
            return n


if __name__ == '__main__':
    # Self-checks (pure arithmetic, no experiment): python3 cost_formulas.py
    n, k, q = 252, 126, 127
    for eps in [0, 5, 20, 60]:
        a = log2_cost_naive(n, k, q, eps)
        b = log2_cost_guided(n, k, q, 0, 0, eps)
        assert abs(a - b) < 1e-9, (eps, a, b)   # Proposition 4.8 with B empty = naive
    assert abs(log2_p_avoid_min_overlap(n, k, 100, 30, 30)) < 1e-12   # B captures every error -> P = 1
    for eps in [5, 20]:   # eta = 1 is uniform sampling
        assert abs(log2_p_avoid_weighted(n, k, 100, 3, eps, 1.0) - log2_p_avoid_min_overlap(n, k, 0, 0, eps)) < 1e-9
    print("naive == guided at nu = u = 0: OK; P_avoid = 1 when u = eps: OK; weighted with eta = 1 == naive: OK")
    print(f"d_GV(252,126,127) = {gilbert_varshamov_bound(n, k, q)}")
    for w in [94, 100, 103, 110, 120]:
        print(f"  w={w}: log2 N_w = {log2_num_codewords(n, k, q, w):6.1f}   "
              f"log2 T_ISD^(1) = {log2_isd_one_codeword(n, k, q, w):6.1f}")
