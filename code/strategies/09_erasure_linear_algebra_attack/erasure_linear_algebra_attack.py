"""
erasure_linear_algebra_attack.py  (strategies/09_erasure_linear_algebra_attack/)

Erasure leakage setting for LEP/PEP, and the linear algebra attack that solves it.

THE SETTING (classical erasure channel on the list representation of Q)
----------------------------------------------------------------------
The secret monomial Q is stored as two lists, exactly as in strategy 07
(generate_random_monomial_as_lists): a permutation list pi and a list of nonzero
values v, so that Q[i, pi[i]] = v[i]. In the erasure setting each list entry is
either observed EXACTLY or ERASED (the adversary learns nothing about it, but knows
which entries were erased). There is no bit noise at all. Two erasure modes:

    - mode="joint":       a fixed fraction eps of ROWS is erased, and the same rows
                          are erased in both lists (whole rows of Q unknown).
    - mode="independent": a fixed fraction eps of entries is erased in each list,
                          chosen independently for the two lists.

For PEP the values are all 1 and public, so only the permutation list is erased
(both modes coincide).

In posterior terms (Section "posterior leakage" of the thesis): an observed entry
has a point-mass posterior (probability 1 on the true value), and an erased entry
has a uniform posterior over its domain. The ranking-based prediction-and-repair
framework gains nothing from such a table (all completions of the erased part are
equally likely), so the natural attack is linear algebra, implemented here.

THE ATTACK
----------
Write G2 = S G1 Q and let H1, H2 be parity-check matrices of G1, G2. Then

    (E1)  G1 Q H2^T = 0      holds for every monomial Q (LEP and PEP),
    (E2)  H1 Q G2^T = 0      holds only when Q Q^T = I, i.e. for PEP
                             (for a general monomial Q Q^T = D^2 != I).

With column-major vec, (E1) is (H2 (x) G1) vec(Q) = 0 and (E2) is
(G2 (x) H1) vec(Q) = 0, which is the stacked H_tilde of
core/instances_generator_monomial_as_list.transform_problem_to_syndrome_decoding.
NOTE: that stacked system is only valid for PEP; for LEP only the (E1) block holds
(checked numerically by sanity_check_relations below).

Known entries are moved to the right-hand side, so only the unknown entries
become variables:
    - rows whose permutation entry is erased (set U, size u) can only have their
      nonzero entry in columns not already used by observed rows (set V, size u):
      u^2 unknowns X[i, j], i in U, j in V;
    - rows whose permutation entry is observed but whose value is erased: one
      scalar unknown at (i, pi[i]).
Optional linear "structure" equations, valid because Q is monomial:
    - PEP: every row of the unknown block sums to 1, and every column sums to 1;
    - LEP: a row in U whose value v[i] was observed sums to v[i].

The system A x = b is solved by Gaussian elimination. If its kernel has dimension
d = 0 the solution is unique and equals the secret. If 0 < d and q^d <= the
enumeration budget, the affine solution space is enumerated and filtered by the
monomial structure and by the check rref(G1 Q) == G2.

Prediction for LEP, mode joint, (E1) only: the coefficient matrix is
H2[:, V] (x) G1[:, U], whose rank is rank(H2_V) * rank(G1_U)
= min(n-k, u) * min(k, u) for random codes. Hence
    d = u^2 - min(k, u) * min(n-k, u),
and the attack succeeds in polynomial time iff u <= min(k, n-k).

Using SageMath. Run (from this folder or from Code/) with:
    sage -python erasure_linear_algebra_attack.py --quick
    sage -python erasure_linear_algebra_attack.py            # full sweep, n <= 64
Results are appended (checkpointed) to results/sweep_<timestamp>.csv
(zoom_<timestamp>.csv with --zoom, ablation_<timestamp>.csv with --ablation);
plot them with visualize_erasure_results.py.
"""
import argparse
import csv
import itertools
import math
import os
import random as pyrandom
import sys
import time
from datetime import datetime

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', '..', 'core'))

from sage.all import GF, matrix, vector, set_random_seed

from instances_generator_monomial_as_list import (
    get_random_generator_matrix,
    generate_random_monomial_as_lists,
    monomial_lists_to_matrix,
    obtain_parity_check_matrix,
)


# ---------------------------------------------------------------------------
# Instance generation: erasure leakage on the two lists
# ---------------------------------------------------------------------------

def generate_erasure_leak_for_lists(permutation, values, erasure_rate, mode="joint",
                                    is_monomial=True, rng=None):
    """
    Leaks the two lists of a monomial through an erasure channel.

    A FIXED number round(erasure_rate * n) of entries is erased (not a random number):
    in mode "joint" the same rows are erased in both lists, in mode "independent" the
    erased positions are drawn independently for each list. For a permutation secret
    (is_monomial=False) the values are public (all 1) and are never erased.

    :param permutation: list of n column indices (the secret permutation)
    :param values: list of n nonzero GF(q) elements (the secret coefficients)
    :param erasure_rate: fraction of entries erased, in [0, 1]
    :param mode: "joint" or "independent"
    :param is_monomial: True for LEP, False for PEP
    :param rng: optional random.Random instance (for reproducibility)
    :return: (leak_permutation, leak_values), lists where an erased entry is None and
             an observed entry equals the true value
    """
    rng = rng or pyrandom.Random()
    n = len(permutation)
    n_erased = int(round(erasure_rate * n))

    erased_perm = set(rng.sample(range(n), n_erased))
    if not is_monomial:
        erased_vals = set()
    elif mode == "joint":
        erased_vals = set(erased_perm)
    elif mode == "independent":
        erased_vals = set(rng.sample(range(n), n_erased))
    else:
        raise ValueError("mode must be 'joint' or 'independent'")

    leak_permutation = [None if i in erased_perm else permutation[i] for i in range(n)]
    leak_values = [None if i in erased_vals else values[i] for i in range(n)]
    return leak_permutation, leak_values


def generate_erasure_LCE_instance(n, k, q, erasure_rate, is_monomial=True, mode="joint",
                                  rng=None):
    """
    Generates an LEP (is_monomial=True) or PEP instance with erasure leakage on the list
    representation of the secret. G1 and G2 are built exactly as in
    generate_noisy_LCE_instance_CBA_bit_flip_lists_version: G1 in RREF, G2 = rref(G1 Q).

    :return: (G1, G2, permutation, values, leak_permutation, leak_values)
    """
    G1 = get_random_generator_matrix(n, k, q).rref()
    permutation, values = generate_random_monomial_as_lists(n, q, is_permutation=not is_monomial)
    Q = monomial_lists_to_matrix(n, q, permutation, values)
    G2 = (G1 * Q).rref()
    leak_permutation, leak_values = generate_erasure_leak_for_lists(
        permutation, values, erasure_rate, mode=mode, is_monomial=is_monomial, rng=rng)
    return G1, G2, permutation, values, leak_permutation, leak_values


def erasure_list_posteriors(leak_permutation, leak_values, n, q):
    """
    Posterior tables of the erasure channel, in list form, for reference / for feeding
    the prediction-and-repair framework if desired.

    perm_post[i] is a dict {column: probability}: point mass on the observed column, or
    uniform over the columns not used by observed rows if the entry was erased.
    val_post[i] is a dict {value: probability}: point mass on the observed value, or
    uniform over GF(q)^* if erased.
    """
    used = {c for c in leak_permutation if c is not None}
    free_cols = [c for c in range(n) if c not in used]
    perm_post, val_post = [], []
    for i in range(n):
        if leak_permutation[i] is not None:
            perm_post.append({leak_permutation[i]: 1.0})
        else:
            perm_post.append({c: 1.0 / len(free_cols) for c in free_cols})
        if leak_values[i] is not None:
            val_post.append({int(leak_values[i]): 1.0})
        else:
            val_post.append({a: 1.0 / (q - 1) for a in range(1, q)})
    return perm_post, val_post


# ---------------------------------------------------------------------------
# Sanity check of the linear relations
# ---------------------------------------------------------------------------

def sanity_check_relations(n=12, k=6, q=127, seed=0):
    """
    Checks numerically that (E1) G1 Q H2^T = 0 holds for LEP and PEP, and that
    (E2) H1 Q G2^T = 0 holds for PEP but NOT for a general monomial (LEP).
    """
    set_random_seed(seed)
    out = {}
    for is_monomial in (False, True):
        G1, G2, perm, vals, _, _ = generate_erasure_LCE_instance(n, k, q, 0.0, is_monomial)
        Q = monomial_lists_to_matrix(n, q, perm, vals)
        H1, H2 = obtain_parity_check_matrix(G1), obtain_parity_check_matrix(G2)
        name = "LEP" if is_monomial else "PEP"
        out[name] = {"E1_holds": (G1 * Q * H2.transpose()).is_zero(),
                     "E2_holds": (H1 * Q * G2.transpose()).is_zero()}
    return out


# ---------------------------------------------------------------------------
# The linear algebra attack
# ---------------------------------------------------------------------------

def _is_valid_candidate(Q, G2, is_monomial=True):
    """
    True if Q is a monomial matrix (a permutation matrix when is_monomial=False).
    The code check rref(G1 Q) == G2 is left to the caller.
    """
    n = Q.nrows()
    if not is_monomial and any(x not in (0, 1) for x in Q.list()):
        return False
    for i in range(n):
        if sum(1 for x in Q.row(i) if x != 0) != 1:
            return False
    for j in range(n):
        if sum(1 for x in Q.column(j) if x != 0) != 1:
            return False
    return True


def erasure_linear_attack(G1, G2, q, leak_permutation, leak_values, is_monomial=True,
                          use_E2=None, use_sum_constraints=True, enum_budget=5000):
    """
    Recovers the secret monomial from an erasure leak by solving the linear system
    described in the module docstring.

    :param G1, G2: generator matrices of the instance (G2 = rref(G1 Q))
    :param q: field size
    :param leak_permutation, leak_values: leaked lists, None for erased entries
    :param is_monomial: True for LEP, False for PEP
    :param use_E2: add the (E2) block H1 Q G2^T = 0. Defaults to True for PEP and False
                   for LEP (where it does not hold)
    :param use_sum_constraints: add the row/column sum equations implied by the
                                monomial structure
    :param enum_budget: enumerate the affine solution space when q^d <= enum_budget
    :return: dict with the recovered matrix (or None) and diagnostics
    """
    F = GF(q)
    n, k = G1.ncols(), G1.nrows()
    if use_E2 is None:
        use_E2 = not is_monomial
    H1 = obtain_parity_check_matrix(G1)
    H2 = obtain_parity_check_matrix(G2)

    # --- Known part Q0 and the unknowns -------------------------------------
    U = [i for i in range(n) if leak_permutation[i] is None]
    used_cols = {leak_permutation[i] for i in range(n) if leak_permutation[i] is not None}
    V = [j for j in range(n) if j not in used_cols]
    u = len(U)
    assert len(V) == u

    Q0 = matrix(F, n, n)
    scalar_rows = []  # permutation observed, value erased -> one scalar unknown
    for i in range(n):
        if leak_permutation[i] is None:
            continue
        if not is_monomial:
            Q0[i, leak_permutation[i]] = F(1)
        elif leak_values[i] is None:
            scalar_rows.append(i)
        else:
            Q0[i, leak_permutation[i]] = F(leak_values[i])

    # variable positions: block X[U, V] in column-major order, then the scalars
    var_pos = [(U[a], V[b]) for b in range(u) for a in range(u)]
    var_pos += [(i, leak_permutation[i]) for i in scalar_rows]
    n_vars = len(var_pos)

    blocks, rhs = [], []

    # --- (E1): G1 Q H2^T = 0  ->  (H2 (x) G1) vec(Q) = 0 ----------------------
    def relation_block(L, R):
        # vec(L X R^T) = (R (x) L) vec(X); column for X[i, j] is kron(R[:, j], L[:, i])
        cols = []
        if u > 0:
            K = R.matrix_from_columns(V).tensor_product(L.matrix_from_columns(U))
            cols.append(K)
        if scalar_rows:
            # explicit kron(R[:, j], L[:, i]) for each scalar unknown at (i, j)
            S = matrix(F, [[r * l for r in R.column(j) for l in L.column(i)]
                           for (i, j) in var_pos[u * u:]]).transpose()
            cols.append(S)
        A = cols[0] if len(cols) == 1 else cols[0].augment(cols[1])
        b = -vector(F, (L * Q0 * R.transpose()).transpose().list())
        return A, b

    if n_vars == 0:
        Qhat = Q0
        ok = (G1 * Qhat).rref() == G2
        return {"Q": Qhat if ok else None, "n_vars": 0, "n_eqs": 0, "rank": 0,
                "kernel_dim": 0, "unique": True, "n_candidates": int(ok),
                "enumerated": False}

    A1, b1 = relation_block(G1, H2)
    blocks.append(A1); rhs.append(b1)
    if use_E2:
        A2, b2 = relation_block(H1, G2)
        blocks.append(A2); rhs.append(b2)

    # --- Structure equations ---------------------------------------------------
    if use_sum_constraints and u > 0:
        rows_s, rhs_s = [], []
        for a, i in enumerate(U):
            target = F(1) if not is_monomial else (
                F(leak_values[i]) if leak_values[i] is not None else None)
            if target is None:
                continue
            r = [F(0)] * n_vars
            for b in range(u):
                r[b * u + a] = F(1)
            rows_s.append(r); rhs_s.append(target)
        if not is_monomial:
            for b in range(u):
                r = [F(0)] * n_vars
                for a in range(u):
                    r[b * u + a] = F(1)
                rows_s.append(r); rhs_s.append(F(1))
        if rows_s:
            blocks.append(matrix(F, rows_s)); rhs.append(vector(F, rhs_s))

    A = blocks[0]
    for B in blocks[1:]:
        A = A.stack(B)
    b = vector(F, sum((list(r) for r in rhs), []))

    # --- Solve -----------------------------------------------------------------
    rank = A.rank()
    d = n_vars - rank
    result = {"n_vars": n_vars, "n_eqs": A.nrows(), "rank": rank, "kernel_dim": d,
              "unique": d == 0, "Q": None, "n_candidates": 0, "enumerated": False}
    try:
        x0 = A.solve_right(b)
    except ValueError:
        return result  # inconsistent: should not happen for a correct instance

    def build(x):
        Qc = matrix(F, Q0)
        for (i, j), val in zip(var_pos, x):
            Qc[i, j] = val
        return Qc

    if d == 0:
        Qhat = build(x0)
        if _is_valid_candidate(Qhat, G2, is_monomial) and (G1 * Qhat).rref() == G2:
            result["Q"] = Qhat
            result["n_candidates"] = 1
        return result

    if q ** d > enum_budget:
        return result

    # --- Enumerate the affine space x0 + ker(A) --------------------------------
    result["enumerated"] = True
    K = A.right_kernel().basis_matrix()
    found = []
    for coeffs in itertools.product(list(F), repeat=d):
        x = x0 + vector(F, coeffs) * K
        Qc = build(x)
        if _is_valid_candidate(Qc, G2, is_monomial) and (G1 * Qc).rref() == G2:
            found.append(Qc)
    result["n_candidates"] = len(found)
    if len(found) == 1:
        result["Q"] = found[0]
    return result


def predicted_kernel_dim_lep_joint(n, k, u):
    """Kernel dimension predicted for LEP, joint erasures, (E1) only, no sum constraints."""
    return u * u - min(k, u) * min(n - k, u)


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

SCENARIOS = [
    # (label, is_monomial, mode, use_sum_constraints)
    ("LEP_joint_E1", True, "joint", False),
    ("LEP_joint_E1_sums", True, "joint", True),
    ("LEP_indep_E1_sums", True, "independent", True),
    ("PEP_E1", False, "joint", False),
    ("PEP_E1E2_sums", False, "joint", True),
]

# Ablation for PEP: separates the effect of the (E2) block from that of the sum equations
ABLATION_SCENARIOS = [
    ("PEP_E1_sums", False, "joint", True),
    ("PEP_E1E2", False, "joint", False),
]

FIELDNAMES = ["scenario", "is_monomial", "mode", "use_E2", "use_sums", "n", "k", "q",
              "erasure_rate", "u", "trial", "seed", "n_vars", "n_eqs", "rank", "kernel_dim",
              "predicted_kernel_dim", "unique", "enumerated", "n_candidates", "success",
              "time_s"]


def run_one(n, k, q, eps, scenario, seed, enum_budget):
    label, is_monomial, mode, use_sums = scenario
    use_E2 = (not is_monomial) and label.startswith("PEP_E1E2")
    set_random_seed(seed)
    rng = pyrandom.Random(seed)
    G1, G2, perm, vals, lp, lv = generate_erasure_LCE_instance(n, k, q, eps, is_monomial,
                                                               mode, rng=rng)
    Q = monomial_lists_to_matrix(n, q, perm, vals)
    t0 = time.time()
    res = erasure_linear_attack(G1, G2, q, lp, lv, is_monomial=is_monomial, use_E2=use_E2,
                                use_sum_constraints=use_sums, enum_budget=enum_budget)
    dt = time.time() - t0
    u = sum(1 for x in lp if x is None)
    return {"scenario": label, "is_monomial": is_monomial, "mode": mode, "use_E2": use_E2,
            "use_sums": use_sums, "n": n, "k": k, "q": q, "erasure_rate": eps, "u": u,
            "seed": seed, "n_vars": res["n_vars"], "n_eqs": res["n_eqs"],
            "rank": res["rank"], "kernel_dim": res["kernel_dim"],
            "predicted_kernel_dim": predicted_kernel_dim_lep_joint(n, k, u),
            "unique": res["unique"], "enumerated": res["enumerated"],
            "n_candidates": res["n_candidates"],
            "success": res["Q"] is not None and res["Q"] == Q, "time_s": round(dt, 4)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--quick", action="store_true", help="small smoke-test sweep")
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--enum-budget", type=int, default=5000)
    p.add_argument("--out", default=None, help="output CSV path")
    p.add_argument("--ns", type=int, nargs="+", default=None, help="override the n values")
    p.add_argument("--qs", type=int, nargs="+", default=None, help="override the q values")
    p.add_argument("--k-ratios", type=float, nargs="+", default=None,
                   help="override the k/n ratios")
    p.add_argument("--ablation", action="store_true",
                   help="run ABLATION_SCENARIOS (PEP: (E2) alone vs sums alone) instead")
    p.add_argument("--zoom", action="store_true",
                   help="instead of the eps grid, run exactly u = u*-1, ..., u*+4 erased rows "
                        "around u* = min(k, n-k), for all scenarios including the ablation")
    p.add_argument("--seed-offset", type=int, default=0,
                   help="first seed (use different offsets when running chunks in parallel)")
    args = p.parse_args()

    print("Sanity check of the linear relations:", sanity_check_relations())

    if args.quick:
        ns, k_ratios, qs = [8, 16], [0.5], [7]
        eps_grid = [i / 8 for i in range(9)]
        trials = args.trials or 3
    else:
        ns, k_ratios, qs = [8, 16, 24, 32, 48, 64], [0.25, 0.5], [7, 127]
        eps_grid = [round(i * 0.05, 2) for i in range(21)]
        trials = args.trials or 10
    ns = args.ns or ns
    qs = args.qs or qs
    k_ratios = args.k_ratios or k_ratios

    prefix = "zoom" if args.zoom else ("ablation" if args.ablation else "sweep")
    out = args.out or os.path.join(
        _THIS_DIR, "results",
        "%s_%s.csv" % (prefix, datetime.now().strftime("%Y%m%dT%H%M%S")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=FIELDNAMES).writeheader()

    seed = args.seed_offset
    for q in qs:
        for n in ns:
            for kr in k_ratios:
                k = max(1, int(round(kr * n)))
                if args.zoom:
                    scen_list = SCENARIOS + ABLATION_SCENARIOS
                    u_star = min(k, n - k)
                    eps_list = [u / n for u in range(max(0, u_star - 1), min(n, u_star + 4) + 1)]
                else:
                    scen_list = ABLATION_SCENARIOS if args.ablation else SCENARIOS
                    eps_list = eps_grid
                for scenario in scen_list:
                    for eps in eps_list:
                        succ = 0
                        for t in range(trials):
                            row = run_one(n, k, q, eps, scenario, seed, args.enum_budget)
                            row["trial"] = t
                            seed += 1
                            succ += row["success"]
                            with open(out, "a", newline="") as fh:
                                csv.DictWriter(fh, fieldnames=FIELDNAMES).writerow(row)
                        print("q=%3d n=%2d k=%2d %-18s eps=%.2f  success %d/%d  d=%s"
                              % (q, n, k, scenario[0], eps, succ, trials, row["kernel_dim"]),
                              flush=True)
    print("Results written to", out)


if __name__ == "__main__":
    main()
