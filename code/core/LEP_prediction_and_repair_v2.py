"""
LEP_prediction_and_repair_v2.py  (Code/core/ - shared library, imported by most strategies/)

File implementing the posterior-guided prediction-and-repair framework for
the Linear Code Equivalence Problem (LEP), under the Bitwise Bayesian
Leakage Model (BBLM). This is the current, actively-used implementation -
archive/lep_prediction_and_repair_v1_superseded.py is an earlier version
kept only for history.

This module builds directly on top of instances_generator.py: it consumes
the noisy hint Q_noisy produced by
generate_noisy_LCE_instance_CBA_bit_flip_version (where alpha is the
probability that a 0-bit flips to 1 and beta is the probability that a
1-bit flips to 0, applied to the binary representation of every entry) and
turns it into (a) an entrywise posterior table, (b) a monomial approximation
Q_hat of the secret Q, and (c) prediction-and-repair procedures that use
Q_hat to recover equivalent codeword pairs (v, w) with v in C, w in C'.

compute_posterior_table_list_based is the one exception: it builds the same
entrywise posterior table (a), but from the list-based leakage produced by
generate_noisy_LCE_instance_CBA_bit_flip_lists_version
(instances_generator_monomial_as_list.py) instead of from a whole-matrix
hint - see its own docstring, and
strategies/07_list_based_prediction_and_repair/list_based_posterior_pseudocode.md,
for why this needed a dedicated construction rather than reusing
compute_posterior_table on a reconstructed matrix. Steps (b) and (c) are
unchanged either way: they only ever consume the abstract
table[i][j] = {a: p_ij(a)} shape, from whichever of the two functions built it.

Implements most of Algorithms 1-14 from the paper's current numbering (the
professor-suggested Two-Vector Model split MonomialApproximation into two
algorithms - Algorithm 5 for the decoupled two-vector case and Algorithm 6
for the full-matrix case - which shifted every algorithm after it up by one
relative to older comments/notes in this codebase; the mapping below is
current as of that split):
    - Algorithm 1  : PredictionAndRepairFramework    -> prediction_and_repair_framework
    - Algorithm 2  : RowScore                        -> row_score / compute_row_scores
    - Algorithm 3  : ScoreToCost                      -> score_to_cost
    - Algorithm 4  : HungarianAssignment              -> hungarian_assignment
    - Algorithm 5  : MonomialApproximationVector       -> monomial_approximation_vector
                     (two-vector / list-based model - see compute_vector_posteriors_list_based)
    - Algorithm 6  : MonomialApproximation            -> monomial_approximation
                     (full-matrix / entrywise model)
    - Algorithm 7  : InducedSDRepair                  -> induced_sd_repair
    - Algorithm 8  : BuildActiveRowLists              -> build_active_row_lists
    - Algorithm 9  : StructuredSDRepair               -> structured_sd_repair
    - Algorithm 10 : PosteriorRepairRadius            -> lives in posterior_repair_radius.py,
                     not in this file
    - Algorithm 11 : MarginalErrorRegion              -> marginal_error_region
    - Algorithm 12 : AssignmentConsistentErrorRegion  -> NOT implemented in this codebase
                     (marginal_error_region is the simpler row-wise selector only)
    - Algorithm 13 : MinimumOverlapSampler            -> minimum_overlap_sampler
    - Algorithm 14 : PosteriorAwarePrangeRepair       -> posterior_aware_prange_repair

Also implements two functions that build the entrywise-shaped posterior
table (a) from list-based leakage - an alternative to feeding
monomial_approximation_vector (Algorithm 5) directly - for reusing
monomial_approximation (Algorithm 6) unchanged on list-based instances:
    - compute_posterior_table_list_based

NOTE: compute_posterior_table_list_based + monomial_approximation is NOT
equivalent to compute_vector_posteriors_list_based + monomial_approximation_vector.
Folding the two independent list posteriors into a single entrywise table and
reusing Algorithm 6's RowScore reintroduces a column-dependent zero-entry
background term that has no counterpart in the paper's Two-Vector Model
(Section 3.5.2 / 5.5) - see the comment above monomial_approximation_vector
for the full argument. Use monomial_approximation_vector (Algorithm 5) for a
MAP estimate that matches the two-vector posterior model the paper proves
optimal (Proposition 1); compute_posterior_table_list_based is kept for
backward compatibility / comparison with the earlier approach.

Using SageMath.
"""
from sage.all import GF, matrix, vector, log as sage_log, RR, random, randint
from scipy.optimize import linear_sum_assignment
import itertools
import copy
import time

from instances_generator import obtain_parity_check_matrix

# A very small floor used instead of 0 inside logarithms, so that a zero
# posterior probability becomes a large negative (but finite) log-score
# rather than -infinity. This keeps every score matrix numerically usable.
LOG_ZERO_FLOOR = 1e-12

# ---------------------------------------------------------------------------
# Verbosity control: module-level switch for the progress prints scattered
# through this file. Off by default (these functions are also used as a
# library); call set_verbose(True) - e.g. from a driver script like
# run_lep_experiments.py - to see per-stage progress while a run is in
# flight, which is useful to tell a slow step apart from a hung one.
# ---------------------------------------------------------------------------
VERBOSE = False


def set_verbose(value):
    """
    Enables or disables the progress prints (_vprint calls) in this module.

    :param value: True to enable prints, False to disable them
    """
    global VERBOSE
    VERBOSE = value


def _vprint(*args, **kwargs):
    """
    Prints only when VERBOSE is enabled (see set_verbose). Forwards all
    arguments to the builtin print, including flush.

    """
    if VERBOSE:
        print(*args, **kwargs)


# ---------------------------------------------------------------------------
# Section 2.3 / Section 4.1: bitwise posterior construction (BBLM)
# ---------------------------------------------------------------------------
def _bits_msb_first(x, r):
    """
    Writes the integer x using r bits, most-significant bit first, matching
    the encoding used by generate_bit_channel_hint.

    :param x: a nonnegative integer, 0 <= x < 2**r
    :param r: the number of bits to use
    :return: a list of r bits (0/1), MSB first
    """
    # the code >> (r - 1 - t) & 1 extracts the bit at position t from the left
    # (most significant bit first)
    return [(x >> (r - 1 - t)) & 1 for t in range(r)]


def _bit_transition_prob(bx, by, alpha, beta):
    """
    Computes the probability that a single true bit bx is observed as by,
    under the asymmetric channel used by generate_bit_channel_hint: a 0-bit
    flips to 1 with probability alpha, and a 1-bit flips to 0 with
    probability beta.

    :param bx: the true bit (0 or 1)
    :param by: the observed bit (0 or 1)
    :param alpha: probability that a 0 bit flips to 1
    :param beta: probability that a 1 bit flips to 0
    :return: Pr[by | bx]
    """
    if bx == 1:
        return beta if by == 0 else (1 - beta)
    return alpha if by == 1 else (1 - alpha)


def build_bit_channel_matrix(q, alpha, beta):
    """
    Precomputes the exact field-level channel Pr[h | x] for every true value
    x and observed hint value h in [0, q - 1], induced by the bitwise
    channel of generate_bit_channel_hint followed by reduction modulo q.
    Since alpha and beta are the same at every matrix position, this table
    only needs to be built once per instance and reused for every entry.

    :param q: size of the (prime) finite field
    :param alpha: probability that a 0 bit flips to 1
    :param beta: probability that a 1 bit flips to 0
    :return: a q x q list of lists, channel[x][h] = Pr[h | x]
    """
    # compute the number of bits needed to represent q-1
    bits_needed = 0
    while (1 << bits_needed) < q:
        bits_needed += 1
    l = 1 << bits_needed

    # save the channel probabilities in a q x q matrix, where channel[x][h] = Pr[h | x]
    # this is basically a table of the probabilities of x being the real value when h is observed
    channel = [[0.0 for _ in range(q)] for _ in range(q)]
    for x in range(q):
        bx = _bits_msb_first(x, bits_needed)
        for y in range(l):
            by = _bits_msb_first(y, bits_needed)

            # Probability that the bitwise channel turns x's bits into y's.
            p_y_given_x = 1.0
            for bxi, byi in zip(bx, by):
                p_y_given_x *= _bit_transition_prob(bxi, byi, alpha, beta)

            h = y % q
            channel[x][h] += p_y_given_x

    return channel


def build_bit_channel_matrix_exact(q, alpha, beta):
    """
    Thesis-exact bitwise posterior channel (Section 2.3 "A General Posterior
    Leakage Model" + the asymmetric bit-channel instantiation in the leakage
    model chapter): Pr[observe the RAW bit string y | true value x], for
    every candidate x in [0, q) and every one of the l = 2**bits_needed
    possible raw observed bit strings y, with NO reduction of y modulo q.

    This is deliberately different from build_bit_channel_matrix above,
    which folds every y into a bucket h = y % q before the table is used,
    i.e. it pools the likelihood of several distinct raw observations into
    one number per (x, h) pair. The thesis's own formula for p_{i,j}(a) (and
    its two-vector counterparts p^perm_i, p^scale_i) is

        p(a) \propto alpha**N01(a) * (1 - alpha)**N00(a)
                      * beta**N10(a) * (1 - beta)**N11(a),      a in X,

    where N_{uv}(a) counts the bit positions where a's own encoding is u and
    the OBSERVED bits are v, and the normalization ranges only over the
    valid candidates a in X (the q field elements, or q - 1 nonzero ones, or
    n column indices) - never over the 2**bits_needed possible bit strings.
    An observed code that happens to fall outside [0, q) (when q is not a
    power of two) is not "folded" into some other value's probability: it
    is simply the one concrete bit string being compared, bit by bit,
    against every valid candidate's own encoding; no candidate ever needs
    to be discarded or merged with another.

    Usage: index this table with the RAW leaked integer (as produced by
    generate_bit_channel_hint_for_list, already masked into
    [0, 2**bit_width - 1] but otherwise unreduced) - do NOT take "% q" (or
    "% n") of the observation before using it here, since doing so would
    silently fall back to the pooled, non-thesis-exact model that
    build_bit_channel_matrix implements.

    :param q: size of the candidate universe (q for field elements/columns,
        or any other modulus used as a candidate-set size - the function is
        generic in this argument, exactly like build_bit_channel_matrix)
    :param alpha: probability that a 0 bit flips to 1
    :param beta: probability that a 1 bit flips to 0
    :return: a q x l list of lists, channel[x][y] = Pr[observe raw y | x],
        for x in [0, q) and y in [0, l), l = 2**bits_needed
    """
    bits_needed = 0
    while (1 << bits_needed) < q:
        bits_needed += 1
    l = 1 << bits_needed

    channel = [[0.0 for _ in range(l)] for _ in range(q)]
    for x in range(q):
        bx = _bits_msb_first(x, bits_needed)
        for y in range(l):
            by = _bits_msb_first(y, bits_needed)

            p_y_given_x = 1.0
            for bxi, byi in zip(bx, by):
                p_y_given_x *= _bit_transition_prob(bxi, byi, alpha, beta)

            channel[x][y] = p_y_given_x

    return channel


def _row_prior(F, n, is_permutation):
    """
    Computes the entrywise prior Pr[Q_ij = a] induced by the row structure
    of a random monomial matrix: exactly one of the n entries in a row is
    nonzero, chosen uniformly among the n columns, and, for LEP, its value
    is uniform over the field. This is the prior used to turn the leakage
    channel into an entrywise posterior (Section 2.3).

    :param F: the base field GF(q)
    :param n: the size of the monomial matrix
    :param is_permutation: if True, the nonzero value is always 1 (PEP)
    :return: a dict {a: Pr[Q_ij = a]}
    """
    # save the prior probabilities in a dict, where prior[a] = Pr[Q_ij = a]
    p_nonzero_here = 1 / n # this is the probability that the non-zero entry is in this column
    p_zero_here = 1 - p_nonzero_here # the probability that the non-zero entry is not in this column

    # if the matrix is a permutation matrix, then the non-zero entry is always 1, 
    # so we can return a dict with only two entries: 0 and 1
    if is_permutation:
        return {F(0): p_zero_here, F(1): p_nonzero_here}

    q = F.cardinality()
    prior = {F(0): p_zero_here}
    for a in F:
        if a != F(0):
            # the prior probability of a non-zero entry is the probability that the non-zero entry 
            # is in this column, divided by the number of non-zero elements in the field
            prior[a] = p_nonzero_here / (q - 1)
    return prior


def compute_posterior_table(hint, alpha, beta, is_permutation=False):
    """
    Builds the entrywise BBLM posterior table p_ij(a) = Pr[Q_ij = a | hint]
    from a hint matrix produced by generate_noisy_LCE_instance_CBA_bit_flip_version,
    using Bayes' rule with the exact bitwise channel of build_bit_channel_matrix
    and the row prior of _row_prior.

    :param hint: the noisy hint matrix, over GF(q) (output of
        generate_noisy_LCE_instance_CBA_bit_flip_version)
    :param alpha: probability that a 0 bit flips to 1
    :param beta: probability that a 1 bit flips to 0
    :param is_permutation: whether hint encodes a PEP secret (values in {0,1})
    :return: an n x n list of dicts, table[i][j] = {a: p_ij(a) for a in Fq}
    """
    F = hint.base_ring()
    q = F.cardinality()
    n = hint.nrows()

    _vprint(f"      [posterior] building n={n} x n={n} table (q={q})...", end='', flush=True)
    t0 = time.time()

    # compute the prior probabilitites for each entry of the matrix
    prior = _row_prior(F, n, is_permutation)
    channel = build_bit_channel_matrix(q, alpha, beta)

    table = [[None for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            h_obs = int(hint[i, j])
            unnormalized = {}
            for a in F:
                x = int(a)
                unnormalized[a] = prior[a] * channel[x][h_obs]

            total = sum(unnormalized.values())
            if total == 0:
                # Degenerate case (should not happen for alpha, beta < 1):
                # fall back to the prior.
                table[i][j] = prior
            else:
                table[i][j] = {a: unnormalized[a] / total for a in F}
        if VERBOSE and n >= 32 and (i + 1) % max(1, n // 10) == 0:
            _vprint(f" row {i + 1}/{n}", end='', flush=True)

    _vprint(f" done ({time.time() - t0:.2f}s)", flush=True)
    return table


def compute_posterior_table_exact(raw_hint, n, q, alpha, beta, is_permutation=False):
    """
    Thesis-exact counterpart of compute_posterior_table for the matrix
    representation: builds the SAME n x n x q shaped posterior table
    p_ij(a) = Pr[Q_ij = a | hint], but from a RAW (unreduced) leaked hint
    - a plain n x n nested list/matrix of Python ints in
    [0, 2**ceil(log2(q)) - 1], exactly as generate_bit_channel_hint
    produces, BEFORE any coercion into GF(q) - and scores every candidate
    directly against that raw observation via build_bit_channel_matrix_exact,
    with no modulo folding, matching Section 2.3's
    p(a) \propto alpha^N01(a) (1-alpha)^N00(a) beta^N10(a) (1-beta)^N11(a)
    formula exactly (see that function's docstring).

    Why this needs its own function rather than changing
    compute_posterior_table in place: compute_posterior_table is still the
    right tool for a hint that has ALREADY been reduced into GF(q) by
    construction - e.g. list_based_row_domains' "naive" reconstruction
    baseline (build_leaked_monomial_matrix), which deliberately wraps noisy
    permutation indices modulo n and reduces noisy values into GF(q) as
    part of being the cruder, lossy comparison point. For such a hint, the
    pooled build_bit_channel_matrix is the CORRECT, self-consistent channel
    (it exactly represents "Pr[observed value, after mod reduction, is
    h]"), and switching it to the exact/unfolded table would silently
    under-count likelihood, since the observation has already lost the
    information the exact formula needs. This function is for the other
    case: a hint that still carries the raw, unreduced leaked integer,
    where the thesis's formula applies directly and no such reduction
    should happen at all.

    :param raw_hint: the RAW noisy hint, an n x n nested list (or any
        structure indexable as raw_hint[i][j]) of plain Python ints, each
        in [0, 2**ceil(log2(q)) - 1] - NOT reduced modulo q, and NOT a
        Sage GF(q) matrix (see generate_bit_channel_hint)
    :param n: degree of the monomial (size of the hint)
    :param q: size of the finite field
    :param alpha: probability that a 0 bit flips to 1
    :param beta: probability that a 1 bit flips to 0
    :param is_permutation: whether hint encodes a PEP secret (values in {0,1})
    :return: an n x n list of dicts, table[i][j] = {a: p_ij(a) for a in Fq},
        in exactly the format compute_posterior_table produces
    """
    F = GF(q)

    _vprint(f"      [posterior_exact] building n={n} x n={n} table (q={q})...",
            end='', flush=True)
    t0 = time.time()

    prior = _row_prior(F, n, is_permutation)
    channel = build_bit_channel_matrix_exact(q, alpha, beta)

    table = [[None for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            h_obs = int(raw_hint[i][j])
            unnormalized = {}
            for a in F:
                x = int(a)
                unnormalized[a] = prior[a] * channel[x][h_obs]

            total = sum(unnormalized.values())
            if total == 0:
                table[i][j] = prior
            else:
                table[i][j] = {a: unnormalized[a] / total for a in F}
        if VERBOSE and n >= 32 and (i + 1) % max(1, n // 10) == 0:
            _vprint(f" row {i + 1}/{n}", end='', flush=True)

    _vprint(f" done ({time.time() - t0:.2f}s)", flush=True)
    return table


def compute_posterior_table_list_based(noisy_permutation, noisy_values, n, q, alpha, beta,
                                        is_permutation=False):
    """
    List-based counterpart of compute_posterior_table (Section 2.3 / Section 4.1, provisional
    Algorithm 13). Builds the SAME n x n x q shaped BBLM posterior table p_ij(a) = Pr[Q_ij = a
    | observation], but from the two independently-leaked lists produced by
    generate_noisy_LCE_instance_CBA_bit_flip_lists_version (noisy_permutation, noisy_values)
    instead of from a single whole-matrix hint.

    Why this needs its own function rather than reusing compute_posterior_table on a
    reconstructed matrix: the permutation list and the values list are each leaked through
    their OWN bitwise channel (bit width ceil(log2(n)) for the permutation, ceil(log2(q)) for
    the values - see instances_generator_monomial_as_list.py), so a single cell (i, j) of the
    monomial is really the AND of two independent observations - "does row i's leaked
    permutation index land on column j" and "what value did row i's leaked coefficient take" -
    not one q-ary observation of the cell itself. Reconstructing the full matrix first
    (build_leaked_monomial_matrix) and feeding that into compute_posterior_table would treat
    those two observations as a single q-ary one and silently discards the permutation
    channel's information whenever the reconstructed cell happens to land on 0. Row i's
    posterior instead factorizes exactly (given the same per-row-independence approximation
    the existing framework already makes) as

        p_ij(a) = Pr[permutation_i = j | noisy_permutation_i] * Pr[values_i = a | noisy_values_i]   for a != 0
        p_ij(0) = 1 - Pr[permutation_i = j | noisy_permutation_i]

    because permutation_i and values_i are independent a priori (row_prior factorizes the
    same way) and are leaked through independent channels. Everything downstream of this
    function (compute_row_scores, hungarian_assignment, monomial_approximation, and the whole
    repair stage) is unaffected - it only ever consumes the abstract table[i][j] = {a: p_ij(a)}
    shape produced here, never the raw hint again.

    :param noisy_permutation: list of n leaked permutation indices (output of
        generate_bit_channel_hint_for_list on the true permutation list), RAW bit-flip
        observations in [0, 2**ceil(log2(n)) - 1] - used directly, with NO reduction modulo
        n, since build_bit_channel_matrix_exact scores every candidate column against this
        exact observed bit string (Section 2.3's posterior formula never reduces the
        observation; it only ever restricts the CANDIDATES to the valid ones)
    :param noisy_values: list of n leaked diagonal values (output of
        generate_bit_channel_hint_for_list on the true values list), RAW bit-flip
        observations in [0, 2**ceil(log2(q)) - 1] - used directly, with NO reduction modulo
        q, for the same reason
    :param n: degree of the monomial (and length of both lists)
    :param q: size of the finite field
    :param alpha: probability that a 0 bit flips to 1
    :param beta: probability that a 1 bit flips to 0
    :param is_permutation: whether the secret is a PEP permutation (values fixed to 1) rather
        than an LEP monomial
    :return: an n x n list of dicts, table[i][j] = {a: p_ij(a) for a in Fq}, in exactly the
        format compute_posterior_table produces
    """
    F = GF(q)

    _vprint(f"      [posterior_list] building n={n} x n={n} table (q={q}) from lists...",
            end='', flush=True)
    t0 = time.time()

    # Two SEPARATE channels, built with the thesis-exact (unfolded) construction: every
    # candidate (column j, or field element a) is scored directly against the RAW observed
    # bit string, exactly as Section 2.3's p(a) \propto alpha^N01 (1-alpha)^N00 beta^N10
    # (1-beta)^N11 formula specifies - see build_bit_channel_matrix_exact's docstring for why
    # this differs from the (pooled, non-thesis) build_bit_channel_matrix.
    channel_n = build_bit_channel_matrix_exact(n, alpha, beta)
    channel_q = build_bit_channel_matrix_exact(q, alpha, beta)

    table = [[None for _ in range(n)] for _ in range(n)]
    for i in range(n):
        h_obs = int(noisy_permutation[i])
        v_obs = int(noisy_values[i])

        # Column posterior: Pr[permutation_i = j | h_obs], for every candidate column j.
        # The row prior here is uniform over the n columns (1/n each), so it cancels out of
        # the normalization and does not need to appear explicitly (unlike _row_prior, whose
        # column-uniform part is likewise a constant factor).
        col_raw = [channel_n[j][h_obs] for j in range(n)]
        col_total = sum(col_raw)
        col_post = [c / col_total for c in col_raw] if col_total > 0 else [1 / n] * n

        # Value posterior: Pr[values_i = a | v_obs], for every nonzero field element a.
        if is_permutation:
            val_post = {F(1): 1.0}
        else:
            val_raw = {a: channel_q[int(a)][v_obs] for a in F if a != F(0)}
            val_total = sum(val_raw.values())
            if val_total > 0:
                val_post = {a: val_raw[a] / val_total for a in val_raw}
            else:
                val_post = {a: 1 / (q - 1) for a in val_raw}

        for j in range(n):
            row_j = {F(0): 1.0 - col_post[j]}
            for a, p in val_post.items():
                row_j[a] = col_post[j] * p
            table[i][j] = row_j

        if VERBOSE and n >= 32 and (i + 1) % max(1, n // 10) == 0:
            _vprint(f" row {i + 1}/{n}", end='', flush=True)

    _vprint(f" done ({time.time() - t0:.2f}s)", flush=True)
    return table


# ---------------------------------------------------------------------------
# Section 4.3: local row optimization  (Algorithm 2: RowScore)
# ---------------------------------------------------------------------------

def _safe_log(p):
    """
    Computes log(p), clipping p away from 0 so the result stays finite.

    :param p: a probability in [0, 1]
    :return: log(max(p, LOG_ZERO_FLOOR)) as a real number
    """
    return sage_log(RR(max(p, LOG_ZERO_FLOOR)))


def row_score(i, j, posterior_row, F):
    """
    Algorithm 2 (RowScore). Computes the optimal nonzero value d_hat_ij and
    the local posterior score s_ij for the hypothesis "row i is assigned to
    column j", following Definition 1 / Section 4.3.2.

    :param i: row index (unused beyond bookkeeping, kept for signature clarity)
    :param j: candidate column index
    :param posterior_row: list of n dicts, posterior_row[l] = p_i,l(.), the
        posterior distributions for every entry of row i
    :param F: the base field GF(q)
    :return: a tuple (d_hat_ij, s_ij)
    """
    # Optimal nonzero value at position (i, j): maximize p_ij(a) over a != 0.
    p_ij = posterior_row[j]
    d_hat = max((a for a in F if a != F(0)), key=lambda a: p_ij.get(a, 0))
    best = _safe_log(p_ij.get(d_hat, 0))

    # Zero-entry contribution: every other column l != j must be zero.
    z_ij = sum(_safe_log(posterior_row[l].get(F(0), 0)) for l in range(len(posterior_row)) if l != j)

    s_ij = best + z_ij
    return d_hat, s_ij


def compute_row_scores(posterior_table, F):
    """
    Computes the full local-score matrix S and value matrix D_loc, using the
    efficient form s_ij = log p_ij(d_hat_ij) + Z_i - log p_ij(0), where
    Z_i = sum_l log p_i,l(0) is precomputed once per row (Section 4.3.3).

    :param posterior_table: the n x n posterior table from compute_posterior_table
    :param F: the base field GF(q)
    :return: a tuple (S, D_loc), each an n x n list of lists
    """
    n = len(posterior_table)
    S = [[0 for _ in range(n)] for _ in range(n)]
    D_loc = [[None for _ in range(n)] for _ in range(n)]

    t0 = time.time()
    _vprint(f"      [row_scores] scoring n={n} rows...", end='', flush=True)

    for i in range(n):
        # Precompute the row's total zero-score once (Section 4.3.3).
        Z_i = sum(_safe_log(posterior_table[i][l].get(F(0), 0)) for l in range(n))

        for j in range(n):
            p_ij = posterior_table[i][j]
            d_hat = max((a for a in F if a != F(0)), key=lambda a: p_ij.get(a, 0))
            best = _safe_log(p_ij.get(d_hat, 0))
            log_zero_ij = _safe_log(p_ij.get(F(0), 0))

            D_loc[i][j] = d_hat
            S[i][j] = best + Z_i - log_zero_ij

        if VERBOSE and n >= 32 and (i + 1) % max(1, n // 10) == 0:
            _vprint(f" row {i + 1}/{n}", end='', flush=True)

    _vprint(f" done ({time.time() - t0:.2f}s)", flush=True)
    return S, D_loc


# ---------------------------------------------------------------------------
# Section 4.4: global monomial optimization
# (Algorithm 3: ScoreToCost, Algorithm 4: HungarianAssignment)
# ---------------------------------------------------------------------------

def score_to_cost(S):
    """
    Algorithm 3 (ScoreToCost). Converts a score matrix (to be maximized)
    into a nonnegative cost matrix (to be minimized), by subtracting every
    entry from the global maximum score.

    :param S: an n x n score matrix (list of lists)
    :return: an n x n cost matrix (list of lists), entries >= 0
    """
    n = len(S)
    M = max(S[i][j] for i in range(n) for j in range(n))
    return [[float(M - S[i][j]) for j in range(n)] for i in range(n)]


def hungarian_assignment(S):
    """
    Algorithm 4 (HungarianAssignment). Finds the permutation pi maximizing
    sum_i s_i,pi(i) by reducing to a minimum-cost assignment problem and
    solving it with the Hungarian algorithm (here, scipy's implementation).

    :param S: an n x n score matrix (list of lists)
    :return: a list pi of length n, where pi[i] is the column assigned to row i
    """
    t0 = time.time()
    _vprint(f"      [hungarian] solving {len(S)}x{len(S)} assignment...", end='', flush=True)
    C = score_to_cost(S)
    row_ind, col_ind = linear_sum_assignment(C)
    # linear_sum_assignment already returns row_ind sorted 0..n-1.
    pi = [None] * len(S)
    for i, j in zip(row_ind, col_ind):
        pi[i] = j
    _vprint(f" done ({time.time() - t0:.2f}s)", flush=True)
    return pi


# ---------------------------------------------------------------------------
# Section 4.5: construction of the monomial approximation
# (Algorithm 5: MonomialApproximation)
# ---------------------------------------------------------------------------

def monomial_approximation(posterior_table, F):
    """
    Algorithm 5 (MonomialApproximation). Combines the local row optimization
    and the global assignment step to build the monomial MAP estimate
    Q_hat of the secret monomial matrix Q, under the entrywise posterior
    approximation of Section 4.1.

    :param posterior_table: the n x n posterior table from compute_posterior_table
    :param F: the base field GF(q)
    :return: a tuple (Q_hat, S, D_loc, pi), where Q_hat is the n x n monomial
        matrix, S/D_loc are the local score/value matrices (reused later by
        the repair modules), and pi is the selected permutation
    """
    n = len(posterior_table)
    _vprint(f"    [monomial_approximation] n={n}")

    # Local stage: score every row-column hypothesis.
    S, D_loc = compute_row_scores(posterior_table, F)

    # Global stage: pick the best perfect matching of rows to columns.
    pi = hungarian_assignment(S)

    # Assemble the monomial matrix from the selected assignment.
    Q_hat = matrix(F, n, n)
    for i in range(n):
        Q_hat[i, pi[i]] = D_loc[i][pi[i]]

    return Q_hat, S, D_loc, pi


# ---------------------------------------------------------------------------
# Section 5.5 / Algorithm 5: MonomialApproximationVector (Two-Vector Model)
#
# Dedicated reconstruction for the list-based (permutation, values) leakage,
# following the paper's decoupled Two-Vector Model exactly, rather than
# routing the two lists through compute_posterior_table_list_based's
# entrywise-table reduction and reusing monomial_approximation (Algorithm 6
# in the current paper numbering - see the note at the top of this file).
#
# That reduction is NOT equivalent to this algorithm: folding the two
# independent posteriors into an entrywise table p_ij(a) and then reusing
# RowScore/Algorithm 6 reintroduces a zero-entry background term
# (Z_i - log p_ij(0)) that depends on the column j through
# p_ij(0) = 1 - p_i^perm(j). That term has no counterpart in the Two-Vector
# Model: because pi(i) and d_i are leaked through independent channels with
# no cross-terms (Section 3.5.2), the joint posterior
#   Pr[(pi, d) | L] ~= prod_i p_i^perm(pi(i)) * prod_i p_i^scale(d_i)
# decouples exactly, with no "entry is zero" concept to marginalize over at
# all (every row of a monomial matrix has exactly one nonzero entry, by
# construction of (pi, d) - unlike the whole-matrix leakage model, where the
# n(n-1) zero positions are genuinely, independently observed). Using this
# function instead of monomial_approximation on a list-based instance keeps
# the MAP estimate faithful to Proposition 1's optimality claim for the
# two-vector posterior model, instead of silently optimizing a different
# (entrywise-style) objective under a name that suggests it's the same one.
# ---------------------------------------------------------------------------

def compute_vector_posteriors_list_based(noisy_permutation, noisy_values, n, q, alpha, beta,
                                          is_permutation=False):
    """
    Builds the two-vector BBLM posteriors p_i^perm(j) = Pr[pi(i) = j | L_pi] and
    p_i^scale(a) = Pr[d_i = a | L_d] directly from the two leaked lists (Section 3.5.2 /
    Section 5.5), WITHOUT recombining them into a single entrywise table. This is the
    input Algorithm 5 (monomial_approximation_vector) expects, and is the vector-model
    counterpart of compute_posterior_table_list_based: that function deliberately builds
    the same n x n x q entrywise SHAPE that compute_posterior_table produces so it can be
    fed into the existing Algorithm 6 pipeline unchanged; this function instead keeps the
    permutation and scale posteriors separate, exactly as Section 3.5.2 defines them, for
    the dedicated Algorithm 5 reconstruction below.

    Candidates are restricted to the valid domains X_perm = {1, ..., n} (returned here
    0-indexed as {0, ..., n-1}) and X_scale = F_q* (Section 5.5.1) simply by construction -
    p_perm[i] only ever has keys in range(n) and p_scale[i] only ever has keys in F \\ {0} -
    so no candidate outside either domain can ever be selected downstream; there is no
    separate truncation step to apply.

    :param noisy_permutation: list of n leaked permutation indices (see
        generate_bit_channel_hint_for_list), RAW bit-flip observations in
        [0, 2**ceil(log2(n)) - 1] - used directly, with NO reduction modulo n (see
        build_bit_channel_matrix_exact's docstring for why)
    :param noisy_values: list of n leaked diagonal values, RAW bit-flip observations in
        [0, 2**ceil(log2(q)) - 1] - used directly, with NO reduction modulo q
    :param n: degree of the monomial (and length of both lists)
    :param q: size of the finite field
    :param alpha: probability that a 0 bit flips to 1
    :param beta: probability that a 1 bit flips to 0
    :param is_permutation: whether the secret is a PEP permutation (values fixed to 1)
        rather than an LEP monomial
    :return: a tuple (p_perm, p_scale):
        - p_perm: list of n dicts, p_perm[i] = {j: Pr[pi(i) = j | L_pi]} for j in range(n)
        - p_scale: list of n dicts, p_scale[i] = {a: Pr[d_i = a | L_d]} for a in F, a != 0
    """
    F = GF(q)

    _vprint(f"      [vector_posteriors] building n={n} vector posteriors (q={q}) from lists...",
            end='', flush=True)
    t0 = time.time()

    # Same two independent channels compute_posterior_table_list_based builds - the
    # thesis-exact (unfolded) construction, scoring every candidate directly against the
    # raw observed bit string (see build_bit_channel_matrix_exact's docstring).
    channel_n = build_bit_channel_matrix_exact(n, alpha, beta)
    channel_q = build_bit_channel_matrix_exact(q, alpha, beta)

    p_perm = [None] * n
    p_scale = [None] * n

    for i in range(n):
        h_obs = int(noisy_permutation[i])
        v_obs = int(noisy_values[i])

        col_raw = [channel_n[j][h_obs] for j in range(n)]
        col_total = sum(col_raw)
        p_perm[i] = ({j: col_raw[j] / col_total for j in range(n)} if col_total > 0
                      else {j: 1 / n for j in range(n)})

        if is_permutation:
            p_scale[i] = {F(1): 1.0}
        else:
            val_raw = {a: channel_q[int(a)][v_obs] for a in F if a != F(0)}
            val_total = sum(val_raw.values())
            p_scale[i] = ({a: val_raw[a] / val_total for a in val_raw} if val_total > 0
                           else {a: 1 / (q - 1) for a in val_raw})

        if VERBOSE and n >= 32 and (i + 1) % max(1, n // 10) == 0:
            _vprint(f" row {i + 1}/{n}", end='', flush=True)

    _vprint(f" done ({time.time() - t0:.2f}s)", flush=True)
    return p_perm, p_scale


def monomial_approximation_vector(p_perm, p_scale, F):
    """
    Algorithm 5 (MonomialApproximationVector). Builds the monomial MAP estimate Q_hat
    directly from the decoupled two-vector posteriors (p_perm, p_scale), under the
    Two-Vector Model of Section 3.5.2 / 5.5 - the list-based counterpart of
    monomial_approximation (Algorithm 6), which instead assumes the full n^2-channel
    entrywise leakage model.

    Because pi(i) and d_i are independent and leaked with no cross-terms, the joint
    objective
        (pi_hat, d_hat) = argmax  sum_i log p_i^perm(pi(i))  +  sum_i log p_i^scale(d_i)
    decouples exactly into an independent per-row scalar maximization (Phase 1) and a
    permutation assignment problem with NO zero-entry background term (Phase 2) - unlike
    RowScore/Algorithm 6, whose score s_ij = log p_ij(d_hat_ij) + Z_i - log p_ij(0) needs
    the background term precisely because the entrywise model observes the n(n-1) zero
    positions directly, which the two-vector model does not (see the module-level comment
    above this function).

    :param p_perm: list of n dicts {j: Pr[pi(i) = j | L]}, from
        compute_vector_posteriors_list_based
    :param p_scale: list of n dicts {a: Pr[d_i = a | L]}, from
        compute_vector_posteriors_list_based
    :param F: the base field GF(q)
    :return: a tuple (Q_hat, S_perm, d_hat, pi_hat):
        - Q_hat: the n x n monomial approximation matrix (Phase 3: Matrix Assembly)
        - S_perm: the n x n permutation log-score matrix, S_perm[i][j] = log p_i^perm(j).
          This has the same shape/role as the S matrix monomial_approximation returns, so
          it plugs directly into posterior_aware_prange_repair / marginal_error_region
          unchanged - see the module docstring's note on what does and does not carry
          over unchanged from the full-matrix repair stage. (build_active_row_lists /
          structured_sd_repair are NOT reusable as-is here: they additionally index
          D_loc[i][j] for every candidate column j, which the decoupled model never
          computes - only d_hat_i, the single value selected independently of j.)
        - d_hat: list of n selected nonzero values, d_hat[i] = the value assigned to row i
        - pi_hat: list of n selected columns, pi_hat[i] = the column assigned to row i
    """
    n = len(p_perm)
    _vprint(f"    [monomial_approximation_vector] n={n}")
    t0 = time.time()

    # Phase 1: local scalar optimization - independent of the column assignment, since
    # p_i^scale(a) does not depend on j (no cross-terms in the two-vector model).
    d_hat = [max(p_scale[i], key=lambda a: p_scale[i][a]) for i in range(n)]

    # Phase 2: global permutation matching - no zero-entry background term (contrast with
    # RowScore's s_ij = log p_ij(d_hat_ij) + Z_i - log p_ij(0) in the full-matrix model).
    S_perm = [[_safe_log(p_perm[i].get(j, 0)) for j in range(n)] for i in range(n)]
    pi_hat = hungarian_assignment(S_perm)

    # Phase 3: matrix assembly.
    Q_hat = matrix(F, n, n)
    for i in range(n):
        Q_hat[i, pi_hat[i]] = d_hat[i]

    _vprint(f"    [monomial_approximation_vector] done ({time.time() - t0:.2f}s)")
    return Q_hat, S_perm, d_hat, pi_hat


def predict_image_from_lists(v, pi_hat, d_hat, F):
    """
    Remark 1 (Action-Based Evaluation). Computes the predicted image w_tilde = v * Q_hat
    directly from the (pi_hat, d_hat) vector pair, without ever assembling the n x n Q_hat
    matrix: w_tilde[pi_hat[i]] = v[i] * d_hat[i] (mod q), for every i. Equivalent to
    predict_image(v, Q_hat) for the Q_hat monomial_approximation_vector would assemble
    from the same (pi_hat, d_hat), but without the O(n) memory / assembly cost of building
    Q_hat explicitly - relevant here because predict_image is called once per enumerated
    low-weight codeword inside the prediction-and-repair loop (Algorithm 1).

    :param v: a row vector v in C (or any length-n vector over F)
    :param pi_hat: list of n selected columns, from monomial_approximation_vector
    :param d_hat: list of n selected nonzero values, from monomial_approximation_vector
    :param F: the base field GF(q)
    :return: the predicted image w_tilde, a length-n vector over F
    """
    n = len(pi_hat)
    w_tilde = vector(F, n)
    for i in range(n):
        # F already represents every element mod q; the "(mod q)" of Remark 1 is exactly
        # this field arithmetic, not a separate reduction step applied on top of it.
        w_tilde[pi_hat[i]] = v[i] * d_hat[i]
    return w_tilde



# ---------------------------------------------------------------------------
# Section 3 / 5.1: prediction step and active-row error analysis
# ---------------------------------------------------------------------------

def predict_image(v, Q_hat):
    """
    Computes the predicted image w_tilde = v * Q_hat of a codeword v under
    the monomial approximation (the fixed prediction step of Algorithm 1).

    :param v: a row vector v in C
    :param Q_hat: the monomial approximation of the secret Q
    :return: the predicted image w_tilde
    """
    return v * Q_hat


def support(v):
    """
    Computes the support A = Supp(v) = { i : v_i != 0 } of a row vector v.

    :param v: a row vector
    :return: a list of the nonzero coordinate indices of v
    """
    return [i for i in range(len(v)) if v[i] != 0]


def active_error_set(v, Q_true, Q_hat):
    """
    Computes the active error set E(v) = { i in Supp(v) : Q_hat_i != Q_i }
    (Definition 2). This uses the true secret Q and is intended for testing
    and analysis only; it is not available to the actual attacker.

    :param v: a row vector v in C
    :param Q_true: the true secret monomial matrix Q
    :param Q_hat: the monomial approximation Q_hat
    :return: the list E(v) of active, incorrectly approximated row indices
    """
    A = support(v)
    return [i for i in A if list(Q_hat[i]) != list(Q_true[i])]


# ---------------------------------------------------------------------------
# Section 5.2: induced syndrome decoding  (Algorithm 6: InducedSDRepair)
# ---------------------------------------------------------------------------

def solve_with_kernel_fallback(H_J, s, F, max_kernel_dim=1):
    """
    Safety net for a Prange trial whose square submatrix H_J is singular.

    If H_J is invertible, returns its unique solution. If it is singular but
    the system H_J e_J = s is consistent, the solutions form the affine space
    e_0 + ker(H_J); when dim ker(H_J) <= max_kernel_dim, all q^dim of them are
    enumerated and one of minimum Hamming weight is returned. Returns None if
    the system is inconsistent or the kernel is too large.

    Why this matters: with the minimum-overlap sampler, B contains the
    predicted columns of every active row, so when the prediction errors only
    affect scalars, B = Supp(vQ) and J contains the support of the codeword
    vQ of C'. Then H'_J is singular in every trial (its columns on Supp(vQ)
    are dependent) and the solutions are e* + lambda (vQ)_J; the minimum-weight
    one is the true prediction error e*.

    :return: a tuple (e_J, kernel_dim) or (None, kernel_dim)
    """
    try:
        e0 = H_J.solve_right(s)
    except ValueError:
        return None, None
    K = H_J.right_kernel()
    d = K.dimension()
    if d == 0:
        return e0, 0
    if d > max_kernel_dim:
        return None, d
    basis = K.basis()
    best, best_w = e0, e0.hamming_weight()
    for coeffs in itertools.product(list(F), repeat=d):
        cand = e0 + sum((c * b for c, b in zip(coeffs, basis)), 0 * e0)
        cw = cand.hamming_weight()
        if cw < best_w:
            best, best_w = cand, cw
    return best, d


def prange_isd(H, s, tau, max_trials, F, progress_every=None, label='naive_prange',
               stats=None, time_limit_s=None, accept=None, kernel_fallback=False):
    """
    A generic Prange information-set-decoding routine, used as the plain
    SDDecode black box inside InducedSDRepair. Repeatedly samples an
    information set I, and whenever the complementary columns J = [n] \\ I
    give an invertible submatrix H_J, solves H_J e_J^T = s and accepts the
    solution if it has weight at most tau. (The Hamming-weight-of-w
    consistency check described in induced_sd_repair is applied by the
    caller after this returns, since this routine only sees e, not w_tilde.)

    :param H: an (n-k) x n parity-check matrix
    :param s: the target syndrome (as a vector over F)
    :param tau: the maximum tolerated Hamming weight of the error
    :param max_trials: the maximum number of information sets to try
    :param F: the base field GF(q)
    :param progress_every: if set, prints one heartbeat line every
        `progress_every` trials - elapsed wall-clock time, trials/second,
        and the best (lowest) error weight seen among rank-invertible
        trials so far, against the target tau. None (the default) prints
        nothing.
    :param label: tag used in the heartbeat line (lets a caller like
        induced_sd_repair identify which algorithm is printing)
    :param stats: optional dict, filled on return with 'trials' (information
        sets sampled, i.e. Gaussian eliminations attempted), 'rank_deficient'
        (trials whose H_J was singular), 'best_weight', 'elapsed_s' and
        'stopped' in {'success', 'max_trials', 'time_limit'} (added for the
        Chapter 5 experiments; None keeps the old behavior)
    :param time_limit_s: optional wall-clock limit in seconds; the decoder
        stops (returning None) once it is exceeded
    :param accept: optional predicate e -> bool applied to every error of
        weight <= tau; when it returns False the decoder keeps sampling
        (counted in stats['rejected']) instead of returning. Used by
        induced_sd_repair to apply the weight-preservation test inside the
        loop, exactly like posterior_aware_prange_repair does
    :param kernel_fallback: if True, a singular H_J is not skipped: the
        minimum-weight solution of the consistent system is used instead
        (solve_with_kernel_fallback); counted in stats['kernel_solves']
    :return: an error vector e of weight <= tau with H*e^T = s, or None on failure
    """
    n = H.ncols()
    r = H.nrows()

    _progress_t0 = time.time()
    _best_weight = None
    _rank_deficient = 0
    _trials = 0
    _rejected = 0
    _kernel_solves = 0

    def _finish(result, stopped):
        if stats is not None:
            stats.update({'trials': _trials, 'rank_deficient': _rank_deficient, 'rejected': _rejected,
                          'kernel_solves': _kernel_solves, 'best_weight': _best_weight, 'stopped': stopped,
                          'elapsed_s': time.time() - _progress_t0})
        return result

    for _trial in range(max_trials):
        if time_limit_s is not None and time.time() - _progress_t0 > time_limit_s:
            return _finish(None, 'time_limit')
        _trials += 1
        if progress_every and (_trial + 1) % progress_every == 0:
            _elapsed = time.time() - _progress_t0
            _rate = (_trial + 1) / _elapsed if _elapsed > 0 else float('inf')
            print(f"  [{label} progress] trial #{_trial + 1}/{max_trials} "
                  f"(elapsed={_elapsed:.1f}s, {_rate:.0f} trials/s): "
                  f"best error weight so far={_best_weight} (target tau={tau})")

        # Sample a candidate set J of r columns to solve on.
        J = list(range(n))
        # Fisher-Yates-style partial shuffle to pick r columns uniformly.
        for idx in range(r):
            swap = randint(idx, n - 1)
            J[idx], J[swap] = J[swap], J[idx]
        J = J[:r]

        H_J = H.matrix_from_columns(J)
        if H_J.rank() < r:
            _rank_deficient += 1
            if not kernel_fallback:
                continue
            e_J, _kdim = solve_with_kernel_fallback(H_J, s, F)
            if e_J is None:
                continue
            _kernel_solves += 1
        else:
            e_J = H_J.solve_right(s)

        e = vector(F, n)
        for pos, col in enumerate(J):
            e[col] = e_J[pos]

        _w = e.hamming_weight()
        if _best_weight is None or _w < _best_weight:
            _best_weight = _w

        if e.hamming_weight() <= tau:
            if accept is None or accept(e):
                return _finish(e, 'success')
            _rejected += 1

    return _finish(None, 'max_trials')


def induced_sd_repair(w_tilde, v, H_prime, tau, max_trials=2000, decoder=None, progress_every=None,
                      stats=None, time_limit_s=None, kernel_fallback=False):
    """
    Algorithm 6 (InducedSDRepair). Attempts to repair a predicted word
    w_tilde into a codeword of C' by solving the induced syndrome decoding
    instance H' * e^T = H' * w_tilde^T for an error e of weight <= tau.

    Accepts a candidate repair only if it also preserves the Hamming weight
    of v: monomial transformations satisfy wt(vQ) = wt(v) exactly
    (Section 2.1), so a repaired word with a different weight cannot be the
    true image of v, regardless of whether its syndrome happens to match.
    Generic syndrome decoding (unlike structured_sd_repair) has no way to
    retry a different error of the same weight class, so on a weight
    mismatch this simply reports Failure rather than returning a
    provably-wrong word.

    :param w_tilde: the predicted word, w_tilde = v * Q_hat
    :param v: the codeword v in C that produced w_tilde, used only to check
        the weight-preservation property above
    :param H_prime: a parity-check matrix of C'
    :param tau: the target decoding radius (Corollary 1 suggests tau = 2*rmax)
    :param max_trials: the trial budget passed to the underlying decoder
    :param decoder: an optional SDDecode callable H, s, tau, max_trials, F -> e;
        defaults to prange_isd
    :param progress_every: forwarded to prange_isd (ignored by a custom
        decoder that doesn't accept it) - see that function's docstring
    :param stats: optional dict forwarded to prange_isd (trial counts, see there)
    :param time_limit_s: optional wall-clock limit forwarded to prange_isd
    :return: the repaired word w in C', or None on Failure
    """
    F = H_prime.base_ring()
    target_weight = v.hamming_weight()
    s = H_prime * w_tilde

    if s.is_zero():
        return w_tilde if w_tilde.hamming_weight() == target_weight else None

    if decoder is None:
        decoder = prange_isd

    if decoder is prange_isd:
        # The weight-preservation test is applied inside the decoder loop, so
        # that a syndrome-only coincidence does not end the search (same
        # behavior as posterior_aware_prange_repair, for a fair comparison).
        e = decoder(H_prime, s, tau, max_trials, F, progress_every=progress_every, label='naive_prange',
                    stats=stats, time_limit_s=time_limit_s, kernel_fallback=kernel_fallback,
                    accept=lambda e_: (w_tilde - e_).hamming_weight() == target_weight)
    else:
        e = decoder(H_prime, s, tau, max_trials, F)
    if e is None:
        return None

    w_candidate = w_tilde - e
    if w_candidate.hamming_weight() != target_weight:
        return None

    return w_candidate


# ---------------------------------------------------------------------------
# Section 5.3: structured syndrome decoding from active rows
# (Algorithm 7: BuildActiveRowLists, Algorithm 8: StructuredSDRepair)
# ---------------------------------------------------------------------------

def row_hypothesis_universe(i, posterior_row, F, n, exclude=None):
    """
    Builds and scores the FULL row-hypothesis candidate universe R_i =
    { R_i(j, a) : j in [n], a in F_q^* } for row i (Definition 9 / Section
    4.3.3's "Candidate Active-Row Generation"), i.e. every (column,
    coefficient) pair, not just the single best coefficient per column.

    This is the piece that build_active_row_lists and build_row_domains
    used to skip: both previously ranked columns by s_i,j = max_a
    gamma_i(j, a) and kept only that one argmax coefficient D_loc[i][j]
    per retained column. That is the WRONG object whenever the true
    coefficient at a retained column is not itself the per-column argmax
    (confirmed on real runs - see list_based_leakage_problem_and_fix.md
    for the list-based instance of exactly this bug, and the thesis
    director's remark, 2026-09-29, that the candidate list L_i must
    contain the real row, "even if it's far behind in the queue" - i.e.
    ranked by score, not pre-filtered down to one coefficient per column).
    The manuscript's own Algorithm 8 (BuildActiveRowLists) is explicit
    that the candidate universe is the full cross product of columns and
    coefficients, scored individually via gamma_i(j, a), with L_i simply
    the top-N_i of THAT set - so this helper builds exactly that set,
    once, and every caller (the tree's build_row_domains and the
    brute-force build_active_row_lists) ranks/truncates it the same way.

    :param i: row index (unused beyond bookkeeping - posterior_row is
        already row i's own posterior)
    :param posterior_row: posterior_table[i], i.e. a length-n list of
        dicts, posterior_row[j] = {a: p_i,j(a) for a in F_q}
    :param F: the base field GF(q)
    :param n: the code length (number of columns)
    :param exclude: an optional (j, a) pair to omit from the universe -
        used to drop the exact keep choice K_i, which callers add back
        separately at cost 0, so it is not duplicated as a cost-1 option
    :return: a list of (j, a, score) triples, sorted by nonincreasing
        score, with score = gamma_i(j, a) = log p_i,j(a) + Z_i - log
        p_i,j(0) (Section 4.2.2's efficient form; Z_i = sum_l log p_i,l(0))
    """
    z_i = sum(_safe_log(posterior_row[l].get(F(0), 0)) for l in range(n))

    candidates = []
    for j in range(n):
        log_zero_j = _safe_log(posterior_row[j].get(F(0), 0))
        base = z_i - log_zero_j
        for a in F:
            if a == F(0):
                continue
            if exclude is not None and (j, a) == exclude:
                continue
            score = _safe_log(posterior_row[j].get(a, 0)) + base
            candidates.append((j, a, score))

    candidates.sort(key=lambda t: t[2], reverse=True)
    return candidates


def build_active_row_lists(v, posterior_table, Q_hat, F, budgets):
    """
    Algorithm 8 (BuildActiveRowLists). For every active row i in Supp(v),
    builds a candidate list L_i of the highest-scoring monomial-row
    replacement hypotheses R_i(j, a), ranked over the FULL candidate
    universe (row_hypothesis_universe) rather than one coefficient per
    column - see that function's docstring for why the old
    per-column-argmax version was wrong.

    :param v: a row vector v in C
    :param posterior_table: the n x n posterior table from
        compute_posterior_table / compute_posterior_table_list_based
    :param Q_hat: the monomial approximation of the secret Q (used only to
        read off each active row's keep choice, so it can be excluded from
        the non-keep candidate universe - see row_hypothesis_universe)
    :param F: the base field GF(q)
    :param budgets: a dict {i: N_i} giving the candidate budget per active row
        (a single int may be passed instead to use the same budget everywhere)
    :return: a tuple (A, L), where A = Supp(v) and L is a dict
        {i: [(row_vector, score), ...]} sorted by decreasing score
    """
    n = len(posterior_table)
    A = support(v)

    # Accept either a per-row dict {i: N_i} or a single scalar budget applied
    # to every active row. IMPORTANT: this must check "not a dict" (i.e.
    # "is it a scalar?"), not "is a dict" - flipping this condition either
    # re-wraps an already-correct dict, or (worse) leaves a scalar budget
    # unconverted, and the .get(...) call below then crashes because a bare
    # number (e.g. Sage's Integer(3)) has no .get method.
    if not isinstance(budgets, dict):
        budgets = {i: budgets for i in A}

    L = {}
    for i in A:
        pi_tilde_i = next(j for j in range(n) if Q_hat[i, j] != 0)
        d_tilde_i = Q_hat[i, pi_tilde_i]
        N_i = budgets.get(i, n)

        universe = row_hypothesis_universe(i, posterior_table[i], F, n,
                                            exclude=(pi_tilde_i, d_tilde_i))
        L_i = []
        for j, a, score in universe[:N_i]:
            row = vector(F, n)
            row[j] = a
            L_i.append((row, score))
        L[i] = L_i

    _vprint(f"        [active_rows] |A|={len(A)} budgets={[len(L[i]) for i in A]}", flush=True)
    return A, L


def _hypothesis_generator(A, L, rmax):
    """
    A complete generator over H_{<=rmax}: enumerates hypotheses (T, (R_i))
    by increasing repair dimension r = 0, 1, ..., rmax, all subsets T of A
    with |T| = r, and all choices of replacement rows from the lists L_i
    (Section 5.3.3). r = 0 is skipped here, since the calling algorithm
    handles the empty-repair case separately via the s = 0 test.

    :param A: the active support Supp(v)
    :param L: the candidate row lists, as returned by build_active_row_lists
    :param rmax: the maximum repair dimension to explore
    :return: a generator yielding (T, {i: row_vector}) hypotheses
    """
    for r in range(1, rmax + 1):
        for T in itertools.combinations(A, r):
            # All choices of one candidate row per index in T.
            choice_lists = [L[i] for i in T]
            for combo in itertools.product(*choice_lists):
                rows = {i: combo[k][0] for k, i in enumerate(T)}
                yield T, rows


def structured_sd_repair(w_tilde, v, H_prime, Q_hat, A, L, rmax):
    """
    Algorithm 8 (StructuredSDRepair). Repairs a predicted word by searching
    over hypotheses for the erroneous active rows of Q_hat, rather than
    treating the prediction error as an arbitrary sparse vector. Accepts
    the first hypothesis whose induced syndrome matches the true syndrome
    AND whose resulting word has the same Hamming weight as v.

    The weight check is not a heuristic: monomial transformations preserve
    Hamming weight exactly (wt(vQ) = wt(v), Section 2.1), so any candidate
    w with wt(w) != wt(v) is provably not the true image of v, no matter
    how its syndrome happens to compare. Without this check, a hypothesis
    can still be accepted purely by coincidence whenever the true active
    error dimension exceeds rmax (or the true replacement row is missing
    from the candidate lists), since the syndrome space H' lives in can be
    small enough for accidental collisions.

    :param w_tilde: the predicted word, w_tilde = v * Q_hat
    :param v: the codeword v in C that produced w_tilde
    :param H_prime: a parity-check matrix of C'
    :param Q_hat: the monomial approximation of the secret Q
    :param A: the active support Supp(v), from build_active_row_lists
    :param L: the candidate row lists, from build_active_row_lists
    :param rmax: the maximum repair dimension to explore
    :return: the repaired word w in C', or None on Failure
    """
    target_weight = v.hamming_weight()

    s = H_prime * w_tilde
    if s.is_zero():
        # w_tilde already lies in C'; this can only be the true image,
        # since it requires no correction at all (E(v) is empty).
        return w_tilde if w_tilde.hamming_weight() == target_weight else None

    # Precompute, for every active row i and candidate R, the syndrome
    # contribution sigma(i, R) = H' * (v_i * (Q_hat_i - R))^T.
    sigma = {}
    for i in A:
        for R, _score in L[i]:
            diff = v[i] * (Q_hat[i] - R)
            sigma[(i, tuple(R))] = H_prime * diff

    # The search space size grows fast with rmax and the per-row budgets
    # (sum_{r=1..rmax} C(|A|, r) * budget^r), so this is the most likely
    # place a run looks "stuck" - report the size and a periodic heartbeat.
    if VERBOSE:
        budget_sizes = [len(L[i]) for i in A]
        avg_budget = sum(budget_sizes) / len(budget_sizes) if budget_sizes else 0
        est_total = sum(
            len(list(itertools.combinations(A, r))) * (avg_budget ** r)
            for r in range(1, rmax + 1)
        )
        _vprint(
            f"        [structured_sd_repair] |A|={len(A)} rmax={rmax} "
            f"est_hypotheses~={est_total:.3g}", flush=True,
        )

    t0 = time.time()
    t_last = t0
    tried = 0
    for T, rows in _hypothesis_generator(A, L, rmax):
        tried += 1
        # Sum the syndrome contributions of the hypothesis' repaired rows.
        s_h = sum((sigma[(i, tuple(rows[i]))] for i in T))

        if s_h == s:
            e_h = sum((v[i] * (Q_hat[i] - rows[i]) for i in T))
            w_candidate = w_tilde - e_h

            # Reject syndrome-only coincidences: a genuine equivalent pair
            # must preserve the Hamming weight of v exactly.
            if w_candidate.hamming_weight() == target_weight:
                _vprint(
                    f"        [structured_sd_repair] found match after "
                    f"{tried} hypotheses ({time.time() - t0:.2f}s)", flush=True,
                )
                return w_candidate
            # Otherwise, keep searching other hypotheses instead of
            # returning a provably-wrong repair.

        now = time.time()
        if VERBOSE and now - t_last >= 5.0:
            _vprint(
                f"        [structured_sd_repair] tried {tried} hypotheses, "
                f"elapsed={now - t0:.1f}s", flush=True,
            )
            t_last = now

    _vprint(
        f"        [structured_sd_repair] exhausted {tried} hypotheses, "
        f"no match ({time.time() - t0:.2f}s)", flush=True,
    )
    return None


# ---------------------------------------------------------------------------
# Section 5.4: posterior-aware Prange repair
# (Algorithm 9: MarginalErrorRegion, Algorithm 11: MinimumOverlapSampler,
#  Algorithm 12: PosteriorAwarePrangeRepair)
# ---------------------------------------------------------------------------

def marginal_error_region(A, Q_hat, S, K_B):
    """
    Algorithm 9 (MarginalErrorRegion). Builds a coordinate-level estimate
    B of the likely support of the prediction error, by taking, for every
    active row, its predicted nonzero column together with its K_B
    highest-scoring alternative columns.

    :param A: the active support Supp(v)
    :param Q_hat: the monomial approximation of the secret Q
    :param S: the local score matrix from monomial_approximation
    :param K_B: the per-row coordinate budget
    :return: a set B of column indices, the estimated error region
    """
    n = Q_hat.ncols()
    B = set()

    for i in A:
        # The coordinate currently predicted for row i is always included,
        # since every erroneous active row contributes its Q_hat entry.
        pi_hat_i = next(j for j in range(n) if Q_hat[i, j] != 0)
        B.add(pi_hat_i)

        top_j = sorted(range(n), key=lambda j: S[i][j], reverse=True)[:K_B]
        B.update(top_j)

    return B


def minimum_overlap_sampler(n, k, B):
    """
    Algorithm 11 (MinimumOverlapSampler). Samples an information set I of
    size k while minimizing its overlap with the estimated error region B,
    by filling I with coordinates outside B first and only reaching into B
    when unavoidable.

    :param n: the code length
    :param k: the information-set size (code dimension)
    :param B: the estimated error region, a set of column indices
    :return: an information set I, as a list of k distinct indices
    """
    G = [j for j in range(n) if j not in B]
    B_list = list(B)

    h_min = max(0, k - len(G))

    I_B = pyrandom_sample(B_list, h_min)
    I_G = pyrandom_sample(G, k - h_min)

    return I_B + I_G


def prediction_error_statistics(w_tilde, w_true, B):
    """
    Chapter 5 measurement helper (Section 4.4.5.6 notation). Uses the true
    image w_true = v Q, so it is only available in controlled experiments.

    :param w_tilde: the predicted word v * Q_hat
    :param w_true: the true image v * Q
    :param B: the error region returned by the selector (any iterable of columns)
    :return: dict with 'eps' = wt(e*), 'nu' = |B|, 'u' = |B cap Supp(e*)|,
        where e* = w_tilde - w_true
    """
    e_star = w_tilde - w_true
    supp = {j for j in range(len(e_star)) if e_star[j] != 0}
    B = set(B)
    return {'eps': len(supp), 'nu': len(B), 'u': len(supp & B)}


def log2_binomial(a, b):
    """log2 C(a, b) via lgamma; -inf when the coefficient is zero."""
    import math
    if b < 0 or a < 0 or b > a:
        return float('-inf')
    return (math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)) / math.log(2)


def log2_p_avoid_min_overlap(n, k, nu, u, eps):
    """
    Proposition 4.8: log2 of the probability that the minimum-overlap
    sampler returns an information set disjoint from the error support.
    nu = u = 0 gives the classical (naive) Prange value C(n-eps, k)/C(n, k).

    :return: log2 P_avoid^min(nu, u, eps) (-inf when it is zero)
    """
    h_min = max(0, k + nu - n)
    return (log2_binomial(nu - u, h_min) - log2_binomial(nu, h_min)
            + log2_binomial(n - nu - eps + u, k - h_min) - log2_binomial(n - nu, k - h_min))


def log2_p_avoid_weighted(n, k, nu, u, eps, eta):
    """
    Proposition 4.9: log2 of the probability that the weighted sampler
    (penalty eta on the coordinates of B) returns an information set
    disjoint from the error support. eta = 1 gives the naive Prange value.

    :return: log2 P_avoid^w(nu, u, eps; eta) (-inf when it is zero)
    """
    import math
    num = [log2_binomial(nu - u, h) + log2_binomial(n - nu - eps + u, k - h) + h * math.log2(eta)
           for h in range(0, k + 1)]
    den = [log2_binomial(nu, h) + log2_binomial(n - nu, k - h) + h * math.log2(eta) for h in range(0, k + 1)]

    def _lse(vals):
        vals = [x for x in vals if x != float('-inf')]
        if not vals:
            return float('-inf')
        m = max(vals)
        return m + math.log2(sum(2 ** (x - m) for x in vals))

    return _lse(num) - _lse(den)


def log2_p_invertible(q, m):
    """log2 prod_{l=1}^{m} (1 - q^{-l}): heuristic invertibility of an m x m matrix over F_q."""
    import math
    return sum(math.log2(1.0 - float(q) ** (-l)) for l in range(1, m + 1))


def weighted_sampler(n, k, B, eta):
    """
    Weighted information-set sampler (Section 4.4.5.3, Proposition 4.9):
    draws a k-subset I with probability proportional to eta^{|I cap B|}.
    Exact sampling in two steps: first h = |I cap B| from
        Pr[h] proportional to C(nu, h) C(n - nu, k - h) eta^h,
    then a uniform h-subset of B and a uniform (k - h)-subset of [n] minus B.
    eta = 1 is uniform (naive) Prange; eta -> 0 tends to the minimum-overlap sampler.

    :param n: the code length
    :param k: the information-set size
    :param B: the error-region estimate (set of columns)
    :param eta: the penalty, 0 < eta <= 1
    :return: an information set I, as a list of k distinct indices
    """
    import math
    from sage.misc.prandom import random as _sage_random   # (the module-level name `random` is shadowed below)
    B_list = list(B)
    G = [j for j in range(n) if j not in B]
    nu, g = len(B_list), len(G)
    hs = list(range(max(0, k - g), min(nu, k) + 1))
    logw = [log2_binomial(nu, h) + log2_binomial(g, k - h) + h * math.log2(eta) for h in hs]
    m = max(logw)
    weights = [2 ** (x - m) for x in logw]
    r = _sage_random() * sum(weights)
    h = hs[-1]
    for hh, wt in zip(hs, weights):
        r -= wt
        if r <= 0:
            h = hh
            break
    return pyrandom_sample(B_list, h) + pyrandom_sample(G, k - h)


def pyrandom_sample(population, size):
    """
    Small helper wrapping a uniform-without-replacement sample, used by
    minimum_overlap_sampler (kept local so the module only depends on
    SageMath's random(), matching the style of instances_generator.py).

    :param population: the list to sample from
    :param size: the number of elements to draw
    :return: a list of `size` distinct elements drawn from population
    """
    pool = list(population)
    sample = []
    for _ in range(size):
        idx = randint(0, len(pool) - 1)
        sample.append(pool.pop(idx))
    return sample


def posterior_aware_prange_repair(w_tilde, v, H_prime, Q_hat, S, k, tau,
                                   K_B=1, max_trials=2000, progress_every=None,
                                   B=None, stats=None, time_limit_s=None, kernel_fallback=False,
                                   sampler='min_overlap', eta=0.1):
    """
    Algorithm 12 (PosteriorAwarePrangeRepair). A lighter repair strategy
    than structured_sd_repair: posterior information is used only to bias
    the choice of Prange information sets away from the estimated error
    region B, after which each trial is an ordinary Prange decoding step.

    :param w_tilde: the predicted word, w_tilde = v * Q_hat
    :param v: the codeword v in C that produced w_tilde
    :param H_prime: a parity-check matrix of C'
    :param Q_hat: the monomial approximation of the secret Q
    :param S: the local score matrix from monomial_approximation
    :param k: the dimension of C' (size of the information set)
    :param tau: the target decoding radius
    :param K_B: the per-row coordinate budget for the error-region selector
    :param max_trials: the maximum number of Prange trials
    :param progress_every: if set, prints one heartbeat line every
        `progress_every` trials - elapsed wall-clock time, trials/second,
        the best (lowest) error weight seen among rank-invertible trials
        so far, and the target tau. None (the default) prints nothing.
    :param B: optional precomputed error region; when given, K_B is ignored.
        Lets an experiment measure (nu, u) on exactly the region used here.
    :param stats: optional dict, filled on return with 'trials',
        'rank_deficient', 'rejected', 'best_weight', 'nu' (= |B|),
        'elapsed_s' and 'stopped' in {'success', 'max_trials', 'time_limit',
        'zero_syndrome'}; also 'kernel_solves' (trials rescued by kernel_fallback)
    :param time_limit_s: optional wall-clock limit in seconds
    :param kernel_fallback: if True, a singular H'_J is not skipped but solved
        with solve_with_kernel_fallback (minimum-weight solution); see that
        function for why this is needed with the minimum-overlap sampler
    :param sampler: 'min_overlap' (Algorithm 18, default) or 'weighted'
        (Proposition 4.9, penalty eta on the coordinates of B). The weighted
        sampler keeps some randomness when n - |B| is close to k, where the
        minimum-overlap sampler returns (almost) the same I in every trial and
        can never succeed if B misses an error coordinate.
    :param eta: penalty of the weighted sampler, 0 < eta <= 1
    :return: the repaired word w in C', or None on Failure

    Default K_B = 1 (Chapter 5 choice): with the marginal selector,
    |B| <= |A| (1 + K_B), and B_pred alone already has |A| = wt(v)
    coordinates, so larger K_B quickly makes |B| exceed n - k and the
    minimum-overlap sampler can no longer avoid B.
    """
    F = H_prime.base_ring()
    n = H_prime.ncols()
    target_weight = v.hamming_weight()
    _progress_t0 = time.time()

    s = H_prime * w_tilde
    if s.is_zero():
        if stats is not None:
            stats.update({'trials': 0, 'rank_deficient': 0, 'rejected': 0, 'best_weight': 0,
                          'nu': None, 'stopped': 'zero_syndrome', 'elapsed_s': 0.0})
        return w_tilde if w_tilde.hamming_weight() == target_weight else None

    A = support(v)
    if B is None:
        B = marginal_error_region(A, Q_hat, S, K_B)
    B = set(B)
    if VERBOSE or progress_every:
        print(f"  [guided_prange] error region |B|={len(B)} / n={n} "
              f"({100 * len(B) / n:.1f}%, K_B={K_B}, |active rows|={len(A)}, n-k={n - k})")

    _best_weight = None
    _rank_deficient = 0
    _rejected = 0
    _trials = 0
    _kernel_solves = 0

    def _finish(result, stopped):
        if stats is not None:
            stats.update({'trials': _trials, 'rank_deficient': _rank_deficient, 'rejected': _rejected,
                          'kernel_solves': _kernel_solves, 'best_weight': _best_weight, 'nu': len(B),
                          'stopped': stopped,
                          'elapsed_s': time.time() - _progress_t0})
        return result

    for _trial in range(max_trials):
        if time_limit_s is not None and time.time() - _progress_t0 > time_limit_s:
            return _finish(None, 'time_limit')
        _trials += 1
        if progress_every and (_trial + 1) % progress_every == 0:
            _elapsed = time.time() - _progress_t0
            _rate = (_trial + 1) / _elapsed if _elapsed > 0 else float('inf')
            print(f"  [guided_prange progress] trial #{_trial + 1}/{max_trials} "
                  f"(elapsed={_elapsed:.1f}s, {_rate:.0f} trials/s): "
                  f"best error weight so far={_best_weight} (target tau={tau})")

        if sampler == 'weighted':
            I = weighted_sampler(n, k, B, eta)
        else:
            I = minimum_overlap_sampler(n, k, B)
        J = [j for j in range(n) if j not in I]

        H_J = H_prime.matrix_from_columns(J)
        if H_J.rank() < len(J):
            _rank_deficient += 1
            if not kernel_fallback:
                continue
            e_J, _kdim = solve_with_kernel_fallback(H_J, s, F)
            if e_J is None:
                continue
            _kernel_solves += 1
        else:
            e_J = H_J.solve_right(s)

        e = vector(F, n)
        for pos, col in enumerate(J):
            e[col] = e_J[pos]

        _w = e.hamming_weight()
        if _best_weight is None or _w < _best_weight:
            _best_weight = _w

        if e.hamming_weight() <= tau:
            w_candidate = w_tilde - e
            # Reject syndrome-only coincidences: a genuine equivalent pair
            # must preserve the Hamming weight of v exactly (Section 2.1).
            if w_candidate.hamming_weight() == target_weight:
                return _finish(w_candidate, 'success')
            # Otherwise, keep trying other information sets.
            _rejected += 1

    return _finish(None, 'max_trials')


# ---------------------------------------------------------------------------
# Section 3.3 / Algorithm 1: enumeration module and top-level framework
# ---------------------------------------------------------------------------

def enum_low_weight_codeword(G, target_weight, max_trials=500):
    """
    A simple black-box enumeration module Enum(C, theta_enum): samples
    random messages until a codeword of Hamming weight at most the
    prescribed target is produced. This is a placeholder implementation;
    any better low-weight codeword generator can be substituted without
    changing the rest of the framework (Section 3.3).

    Note: for a random [n, k] code, the minimum distance is generically
    close to the Singleton bound n - k + 1, so requesting a target_weight
    well below that bound may never succeed. Use
    brute_force_min_weight_codewords (for small q**k) to find an achievable
    target before calling this.

    :param G: a generator matrix of C, in row-reduced echelon form
    :param target_weight: the maximum acceptable Hamming weight of the
        returned codeword (the search accepts weight <= target_weight)
    :param max_trials: the maximum number of sampled messages to try
    :return: a codeword v in C of weight <= target_weight, or None on Failure
    """
    F = G.base_ring()
    k = G.nrows()

    t0 = time.time()
    t_last = t0
    for trial in range(max_trials):
        # Sample a random message with a random number of nonzero entries
        # (from 1 up to all k coordinates), so that every linear combination
        # of rows of G is reachable, not just single scaled rows. Capping
        # num_nonzero at k // 2 (as an earlier version of this function did)
        # restricts v to a scalar multiple of a single row whenever k <= 2,
        # which usually cannot reach the code's actual minimum weight.
        message = vector(F, k)
        num_nonzero = randint(1, k)
        for idx in pyrandom_sample(range(k), num_nonzero):
            a = F.random_element()
            while a == 0:
                a = F.random_element()
            message[idx] = a

        v = message * G
        if 0 < v.hamming_weight() <= target_weight:
            return v

        now = time.time()
        if VERBOSE and now - t_last >= 5.0:
            _vprint(
                f"        [enum_random] trial {trial + 1}/{max_trials} "
                f"target_weight={target_weight} elapsed={now - t0:.1f}s", flush=True,
            )
            t_last = now

    return None

import random

def enum_low_weight_codeword_lee_brickell(G, target_weight, max_trials=1000, p=2):
    """
    Encuentra una palabra de código de peso <= target_weight usando el algoritmo
    de Information Set Decoding (ISD) de Lee-Brickell.

    :param G: Matriz generadora del código (Sage Matrix).
    :param target_weight: Peso Hamming máximo deseado (0 < peso <= target_weight).
    :param max_trials: Número máximo de permutaciones de columnas (Information Sets) a probar.
    :param p: Número de filas a combinar por iteración (típicamente p=1 o p=2).
    :return: Un vector v en el código con 0 < v.hamming_weight() <= target_weight, o None si no se halló.
    """
    F = G.base_ring()
    k = G.nrows()
    n = G.ncols()
    
    # Validar parámetro p
    if p > k:
        p = k

    # Obtener los elementos no nulos del cuerpo (para combinaciones escalares en F_q)
    non_zero_elements = [x for x in F if x != 0]

    for trial in range(max_trials):
        # 1. Seleccionar una permutación aleatoria de las columnas
        perm = list(range(n))
        random.shuffle(perm)
        P = matrix(F, n, n)
        for i, j in enumerate(perm):
            P[i, j] = 1

        G_perm = G * P

        # 2. Intentar poner las primeras k columnas en forma sistemática [I_k | A]
        try:
            # Extraer submatriz de las primeras k columnas
            G_left = G_perm.submatrix(0, 0, k, k)
            if G_left.rank() < k:
                continue # No forma un Information Set válido, probar otra permutación
            
            # Formar [I_k | A] mediante eliminación gaussiana
            G_sys = G_left.inverse() * G_perm
        except:
            continue

        # Extraer la submatriz derecha A de tamaño k x (n - k)
        A = G_sys.submatrix(0, k, k, n - k)

        # 3. Probar combinaciones de p filas de G_sys
        from itertools import combinations, product

        for row_indices in combinations(range(k), p):
            # Probar escalares no nulos para las filas seleccionadas
            for coeffs in product(non_zero_elements, repeat=p):
                
                # Calcular el peso en las últimas (n - k) posiciones
                # v_right = sum(coeffs[i] * A[row_indices[i]])
                v_right = vector(F, n - k)
                for idx, c in zip(row_indices, coeffs):
                    v_right += c * A[idx]

                w_right = v_right.hamming_weight()

                # El peso total en la matriz permutada es p (en las k col) + w_right (en las n-k col)
                if 0 < (p + w_right) <= target_weight:
                    # Reconstruir el mensaje en la base permutada
                    msg_perm = vector(F, k)
                    for idx, c in zip(row_indices, coeffs):
                        msg_perm[idx] = c
                    
                    # Generar la palabra permutada completa
                    v_perm = msg_perm * G_sys
                    
                    # Deshacer la permutación (multiplicar por P^-1, que es P^T)
                    v = v_perm * P.transpose()
                    
                    # Verificación de seguridad
                    if 0 < v.hamming_weight() <= target_weight:
                        return v

    return None


def brute_force_min_weight_codewords(G, cap=200000):
    """
    Exhaustively searches C = <G> for the minimum nonzero Hamming weight and
    the codewords achieving it, by trying every nonzero message in F^k. Only
    intended for small instances where q**k <= cap; useful for picking a
    target_weight for enum_low_weight_codeword that is actually achievable
    (see the Singleton-bound remark in enum_low_weight_codeword).

    :param G: a generator matrix of C
    :param cap: refuse to run (raise ValueError) if q**k exceeds this many
        messages, to avoid an accidental full search over a huge code
    :return: a tuple (min_weight, examples), where examples is a list of up
        to 5 codewords of that minimum weight
    """
    F = G.base_ring()
    q = F.cardinality()
    k = G.nrows()

    if q ** k > cap:
        raise ValueError(
            f"q**k = {q ** k} exceeds cap = {cap}; brute force is not "
            f"intended for instances this large."
        )

    min_weight = None
    examples = []
    for message in itertools.product(F, repeat=k):
        if all(a == 0 for a in message):
            continue
        v = vector(F, message) * G
        w = v.hamming_weight()
        if min_weight is None or w < min_weight:
            min_weight = w
            examples = [v]
        elif w == min_weight and len(examples) < 5:
            examples.append(v)

    return min_weight, examples


def prediction_and_repair_framework(C_gen, C_prime_gen, Q_hat, m_pair, n_iter,
                                     repair_fn, enum_params=None):
    """
    Algorithm 1 (PredictionAndRepairFramework). Repeatedly generates a
    low-weight codeword v in C, computes the fixed prediction
    w_tilde = v * Q_hat, and attempts to repair w_tilde into a codeword of
    C' using the supplied repair module. Successful repairs are stored as
    candidate equivalent codeword pairs.

    :param C_gen: a generator matrix of C
    :param C_prime_gen: a generator matrix of C'
    :param Q_hat: the monomial approximation of the secret Q
    :param m_pair: the target number of candidate pairs to recover
    :param n_iter: the maximum number of iterations (enumeration attempts)
    :param repair_fn: a callable (w_tilde, v) -> w or None, wrapping one of
        induced_sd_repair / structured_sd_repair / posterior_aware_prange_repair
        with its problem-specific arguments already bound
    :param enum_params: optional dict of parameters forwarded to
        enum_low_weight_codeword (e.g. {'target_weight': t, 'max_trials': m})
    :return: the list P of recovered candidate pairs (v, w)
    """
    enum_params = enum_params or {'target_weight': C_gen.ncols() // 4}

    P = []
    for _ in range(n_iter):
        if len(P) >= m_pair:
            break

        v = enum_low_weight_codeword_lee_brickell(C_gen, **enum_params)
        if v is None:
            continue

        w_tilde = predict_image(v, Q_hat)
        w = repair_fn(w_tilde, v)

        if w is not None:
            P.append((v, w))

    return P


if __name__ == "__main__":
    from instances_generator import generate_noisy_LCE_instance_CBA_bit_flip_version

    # --- Example parameters (mirrors instances_generator.py's __main__) ---
    n, k, q = 7, 3, 7
    alpha, beta = 0.01, 0.2  # alpha: Pr[0 -> 1], beta: Pr[1 -> 0]
    F = GF(q)

    # --- Step 1: generate a noisy LEP instance (bitwise leakage channel) ---
    G1, G2, Q, Q_noisy = generate_noisy_LCE_instance_CBA_bit_flip_version(
        n, k, q, alpha, beta, is_monomial=True,
    )

    # --- Step 2: turn the noisy hint into a BBLM posterior table -----------
    posterior_table = compute_posterior_table_exact(Q_noisy, n, q, alpha, beta, is_permutation=False)

    # --- Step 3: build the monomial approximation Q_hat --------------------
    Q_hat, S, D_loc, pi = monomial_approximation(posterior_table, F)

    print("Secret monomial matrix Q:")
    print(Q)
    print("\nMonomial approximation Q_hat:")
    print(Q_hat)
    print("\nNumber of correctly approximated rows:",
          sum(1 for i in range(n) if list(Q_hat[i]) == list(Q[i])), "/", n)

    # --- Step 4: run the prediction-and-repair framework --------------------
    H2 = obtain_parity_check_matrix(G2)
    rmax = 2

    # For this toy size (q**k = 343), find the actual minimum distance of C
    # so that the enumeration module is given a target weight that is
    # achievable. For a random [n, k] code this is generically close to the
    # Singleton bound n - k + 1, so a fixed small constant (e.g. 3) may not
    # correspond to any codeword at all.
    min_weight, _ = brute_force_min_weight_codewords(G1)
    print("\nMinimum distance of C (brute force):", min_weight)

    def repair_fn(w_tilde, v):
        A, L = build_active_row_lists(v, posterior_table, Q_hat, F, budgets=3)
        return structured_sd_repair(w_tilde, v, H2, Q_hat, A, L, rmax)

    pairs = prediction_and_repair_framework(
        G1, G2, Q_hat, m_pair=2, n_iter=200, repair_fn=repair_fn,
        enum_params={'target_weight': min_weight, 'max_trials': 500},
    )

    print("\nRecovered candidate equivalent codeword pairs:")
    for v, w in pairs:
        print("v =", v, " w =", w)