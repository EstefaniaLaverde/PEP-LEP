"""
assignment_error_region.py  (code/core/)

Algorithm 16 of the thesis (AssignmentConsistentErrorRegion): the
assignment-consistent error-region selector, together with the k-best
injective assignment search it needs (Murty's partitioning method on top of
scipy's linear_sum_assignment).

Pure numpy/scipy: the score matrix S may contain Sage reals, they are
converted to floats.

    k_best_injective_assignments(S_A, L)
        the L highest-scoring injective maps of the rows of S_A (|A| x n,
        |A| <= n) to its columns, with their scores, in decreasing order.

    assignment_consistent_error_region(A, pi_hat, S, L, M_B)
        B_assign = B_pred  U  TopM_j(rho(j); M_B), with
        rho(j) = sum_{pi in Pi_A^(L)} omega(pi) 1{j in pi(A)} and
        omega the softmax of the assignment scores (Definition 5.3.12).

Self-test (brute force on small random instances):
    python3 assignment_error_region.py
"""
import heapq
import itertools
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e15  # cost of a forbidden (or -inf score) pair


def _solve(cost, forced, forbidden):
    """
    Minimum-cost injective assignment of the rows of `cost` (m x n, m <= n)
    with forced pairs {row: col} and forbidden pairs {(row, col)}.
    Returns (total cost, tuple of columns) or None if infeasible.
    """
    C = cost.copy()
    for (r, c) in forbidden:
        C[r, c] = _BIG
    for r, c in forced.items():
        keep = C[r, c]
        C[r, :] = _BIG
        C[:, c] = _BIG
        C[r, c] = keep
    rows, cols = linear_sum_assignment(C)
    if np.any(C[rows, cols] >= _BIG):
        return None
    assign = [None] * C.shape[0]
    for r, c in zip(rows, cols):
        assign[r] = int(c)
    return float(cost[rows, cols].sum()), tuple(assign)


def k_best_injective_assignments(S_A, L):
    """
    Murty's algorithm: the L best injective assignments for the score matrix
    S_A (rows = active rows, columns = coordinates), maximizing the total score.

    :param S_A: m x n array-like of scores (m <= n); -inf (or huge negative) entries are forbidden
    :param L: number of assignments to return
    :return: list of (score, assignment) with assignment[r] = column of row r,
        in nonincreasing order of score (fewer than L if fewer exist)
    """
    S = np.array([[float(x) for x in row] for row in S_A], dtype=float)
    m, n = S.shape
    assert m <= n
    finite = np.isfinite(S)
    if not finite.any():
        return []
    M = S[finite].max()
    cost = np.where(finite, M - S, _BIG)

    out = []
    first = _solve(cost, {}, set())
    if first is None:
        return out
    counter = itertools.count()
    heap = [(first[0], next(counter), first[1], {}, frozenset())]
    while heap and len(out) < L:
        c, _, assign, forced, forbidden = heapq.heappop(heap)
        out.append((m * M - c, assign))
        # Partition the remaining solution space (Murty): for each row not yet forced,
        # force the previous rows to their current columns and forbid this row's column.
        forced_now = dict(forced)
        for r in range(m):
            if r in forced:
                continue
            sub_forbidden = forbidden | {(r, assign[r])}
            sol = _solve(cost, forced_now, sub_forbidden)
            if sol is not None:
                heapq.heappush(heap, (sol[0], next(counter), sol[1], dict(forced_now), sub_forbidden))
            forced_now[r] = assign[r]
    return out


def assignment_weights(assignments):
    """Softmax weights omega(pi) of a list of (score, assignment)."""
    scores = np.array([s for s, _ in assignments], dtype=float)
    z = np.exp(scores - scores.max())
    return z / z.sum()


def column_weights(assignments, n):
    """rho(j) = sum_pi omega(pi) 1{j in pi(A)} for j in range(n)."""
    rho = np.zeros(n)
    for w, (_, assign) in zip(assignment_weights(assignments), assignments):
        rho[list(assign)] += w
    return rho


def region_from_rho(B_pred, rho, M_B):
    """B_pred U TopM_j(rho(j); M_B), keeping only columns with rho(j) > 0."""
    order = [j for j in np.argsort(-rho, kind='stable') if rho[j] > 0]
    return set(B_pred) | set(int(j) for j in order[:max(0, int(M_B))])


def assignment_consistent_error_region(A, pi_hat, S, L, M_B, assignments=None):
    """
    Algorithm 16 (AssignmentConsistentErrorRegion).

    :param A: the active support Supp(v) (list of row indices)
    :param pi_hat: pi_hat[i] = predicted column of row i (nonzero column of Q_hat)
    :param S: the n x n local score matrix of the monomial approximation
    :param L: number of retained assignments
    :param M_B: coordinate budget
    :param assignments: optional precomputed output of k_best_injective_assignments
        on the rows A of S (lets a caller reuse one search for several M_B and L <= its length)
    :return: (B_assign, rho)
    """
    n = len(S)
    A = list(A)
    if assignments is None:
        assignments = k_best_injective_assignments([S[i] for i in A], L)
    assignments = assignments[:L]
    B_pred = {int(pi_hat[i]) for i in A}
    rho = column_weights(assignments, n) if assignments else np.zeros(n)
    return region_from_rho(B_pred, rho, M_B), rho


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _brute_force(S, L):
    S = np.asarray(S, dtype=float)
    m, n = S.shape
    sols = []
    for cols in itertools.permutations(range(n), m):
        sc = sum(S[r, c] for r, c in enumerate(cols))
        if math.isfinite(sc):
            sols.append((sc, cols))
    sols.sort(key=lambda t: -t[0])
    return sols[:L]


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    for trial in range(300):
        m = int(rng.integers(1, 5))
        n = int(rng.integers(m, 7))
        S = rng.normal(size=(m, n))
        if trial % 3 == 0:  # some forbidden pairs
            S[rng.random(size=(m, n)) < 0.2] = -np.inf
        L = int(rng.integers(1, 15))
        got = k_best_injective_assignments(S, L)
        ref = _brute_force(S, L)
        assert len(got) == len(ref), (trial, len(got), len(ref))
        for (sg, ag), (sr, _) in zip(got, ref):
            assert abs(sg - sr) < 1e-9, (trial, sg, sr)
            assert abs(sum(S[r, c] for r, c in enumerate(ag)) - sg) < 1e-9
        assert len(set(a for _, a in got)) == len(got)  # distinct
    # rho sums to |A| and B contains B_pred
    S = rng.normal(size=(6, 6))
    pi_hat = list(linear_sum_assignment(-S)[1])
    B, rho = assignment_consistent_error_region(range(6)[:3], pi_hat, S, 5, 4)
    assert abs(rho.sum() - 3) < 1e-9 and {pi_hat[i] for i in range(3)} <= B
    print('assignment_error_region self-test OK (300 random instances vs brute force)')
