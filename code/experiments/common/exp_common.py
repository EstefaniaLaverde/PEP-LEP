"""
exp_common.py  (code/experiments/common/)

Shared configuration and instance construction for every Chapter 5
experiment (5.3 to 5.7). Every run script imports from here, so that:

  * the alpha/beta convention is the same everywhere:
        alpha = Pr[Y = 1 | B = 0]  (0 -> 1 flips)
        beta  = Pr[Y = 0 | B = 1]  (1 -> 0 flips);
  * the same (n, channel, representation, seed) produces the SAME instance
    in every experiment (same planted codeword v, same secret Q, same
    leakage), so 5.3/5.4/5.5/5.6/5.7 can be compared instance by instance;
  * the two-vector ("list_based") representation is reconstructed with
    Algorithm 5 (monomial_approximation_vector), exactly as in Section 5.2,
    and the matrix ("monomial_based") representation with Algorithm 6;
  * the guided Prange error region uses the marginal selector with K_B = 1.

Seeding. Each component of an instance is drawn from its own Sage random
stream, derived deterministically from the instance seed:
    secret Q          <- stream 1 (depends on n, q, seed only)
    leakage           <- stream 2 (depends on n, q, seed, channel, representation)
    planted codeword  <- stream 3 (depends on n, q, w, seed)
    rest of G         <- stream 4 (depends on n, k, q, w, seed)
so that, e.g., the secret is the same for all channels and both
representations, and skipping the construction of G (weight sweep of 5.5)
does not change v or Q.

Run every script with SageMath (`sage -python script.py ...`), from any
directory: the sys.path bootstrap below resolves core/ and the list-based
row-domain module of strategies/07 relative to this file.
"""
import csv
import math
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
for _p in [os.path.join(CODE_DIR, 'core'),
           os.path.join(CODE_DIR, 'strategies', '07_list_based_prediction_and_repair'),
           _THIS_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sage.all import GF, matrix, vector, set_random_seed  # noqa: E402

from instances_generator import obtain_parity_check_matrix  # noqa: E402
from instances_generator_monomial_as_list import (  # noqa: E402
    generate_bit_channel_hint,
    generate_bit_channel_hint_for_list,
    generate_random_monomial_as_lists,
    monomial_lists_to_matrix,
)
from LEP_prediction_and_repair_v2 import (  # noqa: E402
    compute_posterior_table_exact,
    compute_vector_posteriors_list_based,
    monomial_approximation,
    monomial_approximation_vector,
    marginal_error_region,
    prediction_error_statistics,
    support,
    set_verbose,
)
from posterior_repair_radius import (  # noqa: E402
    active_row_error_probabilities,
    active_row_error_probabilities_vector,
    poisson_binomial_pmf,
    repair_radius_from_pmf,
)

set_verbose(False)

# ---------------------------------------------------------------------------
# Global experimental conventions (Section 5.1)
# ---------------------------------------------------------------------------

RATE_DENOMINATOR = 2          # k = n / 2
WEIGHT_FACTOR = 1.1           # w = round(1.1 * d_GV)
Q_DEFAULT = 127               # field of LESS
K_B = 1                       # marginal error-region selector budget (guided Prange)
ETA = 0.1                     # penalty of the weighted sampler (weighted_prange), Proposition 4.9
KERNEL_FALLBACK = True        # Prange safety net: solve singular H'_J by min-weight over its kernel (both variants)
DELTAS = [0.5, 0.3, 0.1, 0.05, 0.01]   # target failure probabilities for r_max
DELTA_REPAIR = 0.05           # delta used to set r_max (tree) and tau = 2 r_max (Prange) in 5.6/5.7
REPRESENTATIONS = ['monomial_based', 'list_based']

# Channels. alpha = Pr[0 -> 1] is always the SMALL probability and beta =
# Pr[1 -> 0] the dominant one, with the grids of Section 5.2 (as in
# representation_noise_comparison.ipynb):
ALPHAS = [0.001, 0.005, 0.01, 0.015, 0.02]   # Pr[0 -> 1]
BETAS = [0.01, 0.05, 0.1, 0.15, 0.2]         # Pr[1 -> 0]
SYMMETRIC_PS = [0.001, 0.01, 0.05]           # symmetric levels at which the repair can be expected to work (5.2.2)

# 'family' is used for grouping in the figures. Labels: sym_p<p>,
# asym_a<alpha>_b<beta>, zA0_b<beta> (alpha = 0), zB0_a<alpha> (beta = 0).


def channel(family, alpha, beta):
    """(label, family, alpha, beta) for a channel."""
    if family == 'symmetric':
        assert alpha == beta
        return (f'sym_p{alpha:g}', family, alpha, beta)
    if family == 'asymmetric':
        return (f'asym_a{alpha:g}_b{beta:g}', family, alpha, beta)
    if family == 'z_alpha0':
        assert alpha == 0
        return (f'zA0_b{beta:g}', family, 0.0, beta)
    if family == 'z_beta0':
        assert beta == 0
        return (f'zB0_a{alpha:g}', family, alpha, 0.0)
    raise ValueError(family)


# Every experiment (5.3 to 5.6) uses the same channels: the symmetric levels,
# the full 5 x 5 asymmetric grid ALPHAS x BETAS, the Z-channel alpha = 0 with
# beta in BETAS, and the Z-channel beta = 0 with alpha in ALPHAS.
ALL_CHANNELS = ([channel('symmetric', p, p) for p in SYMMETRIC_PS]
                + [channel('asymmetric', a, b) for a in ALPHAS for b in BETAS]
                + [channel('z_alpha0', 0.0, b) for b in BETAS]
                + [channel('z_beta0', a, 0.0) for a in ALPHAS])
REPAIR_CHANNELS = ALL_CHANNELS
# 5.5 (cost at LESS-I): the same asymmetric and Z grids, with a finer symmetric
# grid to locate the crossover with the no-leakage baseline.
FINE_CHANNELS = ([channel('symmetric', p, p) for p in [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]]
                 + [c for c in ALL_CHANNELS if c[1] != 'symmetric'])
CHANNELS_BY_LABEL = {c[0]: c for c in ALL_CHANNELS + FINE_CHANNELS}

# Search-tree candidate budget per active row, same formula as the earlier
# strategies (L ~= 143 at (n, q) = (252, 127)).
L_MIN = 20
L_SCALE = 0.8


def tree_budget(n, q):
    return max(L_MIN, math.ceil(L_SCALE * math.sqrt(n * (q - 1))))


def gilbert_varshamov_bound(n, k, q):
    """
    Same definition as strategies/05_full_parameter_sweep/run_lep_experiments.py
    (largest d with sum_{i=0}^{d-2} C(n-1, i)(q-1)^i < q^(n-k)), copied here
    so that the experiments do not import that legacy module. Gives
    d_GV(252, 126, 127) = 94.
    """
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


def default_weight(n, k, q):
    return max(1, round(WEIGHT_FACTOR * gilbert_varshamov_bound(n, k, q)))


# ---------------------------------------------------------------------------
# Deterministic seed streams
# ---------------------------------------------------------------------------

_REP_CODE = {'monomial_based': 1, 'list_based': 2}


def _stream_seed(stream, *parts):
    """Deterministic 62-bit seed from a stream id and integer/float parts."""
    h = 1469598103934665603  # FNV-1a 64-bit offset basis
    for x in (stream,) + parts:
        for byte in repr(x).encode():
            h ^= byte
            h = (h * 1099511628211) % (1 << 64)
    return h % (1 << 62)


def _channel_code(alpha, beta):
    return (round(alpha * 1e6), round(beta * 1e6))


# ---------------------------------------------------------------------------
# Instance construction
# ---------------------------------------------------------------------------

def random_weight_vector(F, n, w):
    """Uniform vector of F^n with exactly w nonzero coordinates (uniform support, uniform nonzero values)."""
    from sage.all import Subsets
    support_set = sorted(Subsets(range(n), w).random_element())
    v = vector(F, n)
    for j in support_set:
        a = F.random_element()
        while a == 0:
            a = F.random_element()
        v[j] = a
    return v


def make_secret(n, q, seed):
    """Secret monomial Q as (permutation, values) and as a matrix. Stream 1."""
    set_random_seed(_stream_seed(1, n, q, seed))
    permutation, values = generate_random_monomial_as_lists(n, q, is_permutation=False)
    Q = monomial_lists_to_matrix(n, q, permutation, values)
    return permutation, values, Q


def make_approximation(n, q, alpha, beta, representation, seed, permutation, values, Q):
    """
    Leaks the secret through the requested representation (stream 2) and
    builds the monomial approximation.

    :return: dict with keys
        Q_hat, S, pi_hat, d_hat, representation,
        posterior_table (matrix representation only, else None),
        p_perm, p_scale (two-vector representation only, else None),
        rows_correct (fraction of rows of Q_hat equal to those of Q),
        t_leak_posterior_s, t_approx_s
    """
    F = GF(q)
    set_random_seed(_stream_seed(2, n, q, seed, _channel_code(alpha, beta), _REP_CODE[representation]))

    t0 = time.time()
    posterior_table = p_perm = p_scale = None
    if representation == 'monomial_based':
        Q_noisy = generate_bit_channel_hint(Q, q, alpha, beta)
        posterior_table = compute_posterior_table_exact(Q_noisy, n, q, alpha, beta, is_permutation=False)
        t1 = time.time()
        Q_hat, S, _D_loc, pi_hat = monomial_approximation(posterior_table, F)
        d_hat = [Q_hat[i, pi_hat[i]] for i in range(n)]
    elif representation == 'list_based':
        perm_bits = math.ceil(math.log2(n))
        value_bits = math.ceil(math.log2(q))
        noisy_permutation = generate_bit_channel_hint_for_list(permutation, alpha, beta, bit_width=perm_bits)
        noisy_values = generate_bit_channel_hint_for_list(values, alpha, beta, bit_width=value_bits)
        p_perm, p_scale = compute_vector_posteriors_list_based(
            noisy_permutation, noisy_values, n, q, alpha, beta, is_permutation=False)
        t1 = time.time()
        Q_hat, S, d_hat, pi_hat = monomial_approximation_vector(p_perm, p_scale, F)
    else:
        raise ValueError(f"unknown representation {representation!r}")
    t2 = time.time()

    rows_correct = sum(1 for i in range(n) if pi_hat[i] == permutation[i] and d_hat[i] == values[i]) / n
    return {
        'Q_hat': Q_hat, 'S': S, 'pi_hat': list(pi_hat), 'd_hat': list(d_hat),
        'representation': representation,
        'posterior_table': posterior_table, 'p_perm': p_perm, 'p_scale': p_scale,
        'rows_correct': rows_correct,
        't_leak_posterior_s': t1 - t0, 't_approx_s': t2 - t1,
    }


def make_planted_code(n, k, q, w, seed, Q, build_code=True):
    """
    Planted codeword v of weight exactly w (stream 3) and, if build_code,
    a full-rank generator matrix G1 with v as first row (stream 4),
    G2 = RREF(G1 Q) and a parity-check matrix H2 of C' = C Q.
    """
    F = GF(q)
    set_random_seed(_stream_seed(3, n, q, w, seed))
    v = random_weight_vector(F, n, w)
    out = {'v': v, 'w': w, 'G1': None, 'G2': None, 'H2': None, 't_code_s': 0.0}
    if not build_code:
        return out
    t0 = time.time()
    set_random_seed(_stream_seed(4, n, k, q, w, seed))
    rows = [v]
    current = matrix(F, rows)
    while len(rows) < k:
        candidate = vector(F, [F.random_element() for _ in range(n)])
        trial = current.stack(candidate)
        if trial.rank() == len(rows) + 1:
            rows.append(candidate)
            current = trial
    G1 = matrix(F, rows)
    G2 = (G1 * Q).rref()
    H2 = obtain_parity_check_matrix(G2)
    out.update({'G1': G1, 'G2': G2, 'H2': H2, 't_code_s': time.time() - t0})
    return out


def row_error_probabilities(approx, A):
    """Per-active-row posterior error probabilities q_i (matrix or two-vector version)."""
    if approx['representation'] == 'monomial_based':
        return active_row_error_probabilities(approx['posterior_table'], approx['pi_hat'], A)
    return active_row_error_probabilities_vector(
        approx['p_perm'], approx['p_scale'], approx['pi_hat'], approx['d_hat'], A)


def rmax_for_deltas(p_list, deltas=DELTAS):
    """Poisson-binomial PMF of r(v) and the quantile r_max for every delta."""
    D = poisson_binomial_pmf(p_list)
    return {d: repair_radius_from_pmf(D, d) for d in deltas}, D


def assemble_instance(n, k, q, w, channel, representation, seed, permutation, values, Q, approx,
                      build_code=True):
    """
    Completes an instance from an already computed secret and approximation
    (lets the 5.5 weight sweep reuse one approximation for many weights).
    See build_instance for the meaning of the returned keys.
    """
    label, family, alpha, beta = channel
    code = make_planted_code(n, k, q, w, seed, Q, build_code=build_code)
    v = code['v']
    A = support(v)
    t0 = time.time()
    p_err = row_error_probabilities(approx, A)
    rmax, pmf = rmax_for_deltas([p_err[i] for i in A])
    t_rmax = time.time() - t0

    t0 = time.time()
    B = marginal_error_region(A, approx['Q_hat'], approx['S'], K_B)
    t_B = time.time() - t0

    w_tilde = v * approx['Q_hat']
    w_true = v * Q
    err = prediction_error_statistics(w_tilde, w_true, B)
    erroneous = [i for i in A if approx['pi_hat'][i] != permutation[i] or approx['d_hat'][i] != values[i]]

    return {
        'n': n, 'k': k, 'q': q, 'w': w, 'd_gv': gilbert_varshamov_bound(n, k, q),
        'channel': label, 'family': family, 'alpha': alpha, 'beta': beta,
        'representation': representation, 'seed': seed,
        'F': GF(q), 'Q': Q, 'permutation': permutation, 'values': values,
        'approx': approx, 'code': code, 'v': v, 'A': A,
        'p_err': p_err, 'rmax': rmax, 'pmf': pmf, 'B': B,
        'w_tilde': w_tilde, 'w_true': w_true,
        'truth': {'r_v': len(erroneous), 'erroneous': set(erroneous), **err},
        'times': {'t_leak_posterior_s': approx['t_leak_posterior_s'], 't_approx_s': approx['t_approx_s'],
                  't_code_s': code['t_code_s'], 't_rmax_s': t_rmax, 't_B_s': t_B},
    }


def build_instance(n, q, channel, representation, seed, w=None, k=None, build_code=True):
    """
    Full Chapter 5 instance: secret, leakage, approximation, planted
    codeword and codes, plus every ground-truth quantity measured in 5.3/5.4.

    :param channel: a tuple (label, family, alpha, beta) from ALL_CHANNELS
    :return: dict with the instance parameters, 'Q', 'approx' (see
        make_approximation), 'code' (see make_planted_code), 'v', 'A' =
        Supp(v), 'p_err' (q_i per active row), 'rmax' ({delta: r_max}),
        'B' (error region, K_B), 'w_tilde', 'w_true' = vQ, 'truth'
        (r_v, erroneous rows, eps, nu, u; uses Q) and 'times'
    """
    label, family, alpha, beta = channel
    k = k if k is not None else n // RATE_DENOMINATOR
    w = w if w is not None else default_weight(n, k, q)
    permutation, values, Q = make_secret(n, q, seed)
    approx = make_approximation(n, q, alpha, beta, representation, seed, permutation, values, Q)
    return assemble_instance(n, k, q, w, channel, representation, seed, permutation, values, Q, approx,
                             build_code=build_code)


# ---------------------------------------------------------------------------
# Small CLI / CSV helpers shared by the run scripts
# ---------------------------------------------------------------------------

def parse_shard(text):
    """'i/N' -> (i, N), 0 <= i < N. Lets several processes split one grid."""
    if not text:
        return 0, 1
    i, N = (int(x) for x in text.split('/'))
    assert 0 <= i < N
    return i, N


def select_shard(items, shard):
    i, N = shard
    return [x for idx, x in enumerate(items) if idx % N == i]


def completed_keys(path, key_fields):
    """Set of key tuples already present in a results CSV (for resuming)."""
    if not os.path.exists(path):
        return set()
    with open(path, newline='') as f:
        return {tuple(str(row[k]) for k in key_fields) for row in csv.DictReader(f)}


def completed_keys_any(pattern, key_fields):
    """
    Union of completed_keys over every CSV matching a glob pattern, so that a
    sharded run also skips what an unsharded run (or a run with another number
    of shards) already wrote, and vice versa.
    """
    import glob
    done = set()
    for path in glob.glob(pattern):
        done |= completed_keys(path, key_fields)
    return done


def key_of(record, key_fields):
    return tuple(str(record[k]) for k in key_fields)


class CsvAppender:
    """Appends dict rows to a CSV, writing the header once and flushing every row."""

    def __init__(self, path, fieldnames):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        new = not os.path.exists(path)
        self._f = open(path, 'a', newline='')
        self._w = csv.DictWriter(self._f, fieldnames=fieldnames, extrasaction='ignore')
        if new:
            self._w.writeheader()

    def write(self, row):
        self._w.writerow(row)
        self._f.flush()

    def close(self):
        self._f.close()


def sage_version():
    try:
        import sage.version
        return sage.version.version
    except Exception:
        return 'unknown'
