"""
less_scale_repair_algorithm_comparison.py  (Code/tests/)

Head-to-head comparison of the THREE repair algorithms this codebase
implements, at LESS's actual NIST Category 1 parameters only
(n, k, q) = (252, 126, 127) - see the comment in
strategies/05_full_parameter_sweep/run_lep_experiments.py for why this is
"the" LESS-scale instance already used throughout this repo:

  - 'search_tree'    - structured_sd_repair_bestfirst, the Section 5
                       best-first search tree (RowEnumerationIterator /
                       build_row_domains[_list_based]) from
                       strategies/08_structured_repair_search_tree/ - uses
                       the FULL posterior to guide a combinatorial search
                       over active-row hypotheses.
  - 'guided_prange'  - posterior_aware_prange_repair (Algorithm 12) - a
                       much lighter strategy: posterior information (Q_hat,
                       S) is used only to bias which columns an ordinary
                       Prange information-set sampler avoids, after which
                       each trial is a plain Prange decoding step.
  - 'naive_prange'   - induced_sd_repair (Algorithm 6) - plain
                       uniformly-random-information-set Prange decoding,
                       with NO posterior guidance at all. This is the
                       baseline every other algorithm here is implicitly
                       being compared against.

All three are run against the SAME instance (same planted codeword, same
noisy leakage, same Q_hat/S/posterior_table/departure radius r) per
(alpha, beta, delta, representation, seed) grid point, so the comparison
isolates the repair algorithm itself, not differences in how the instance
happened to be built or reconstructed. In particular, for 'list_based'
instances, Q_hat/S/pi/posterior_table are all built the SAME way
planted_codeword_repair_test_search_tree.py's own 'list_based' branch
does - the folded compute_posterior_table_list_based + monomial_approximation
path (NOT monomial_approximation_vector's decoupled Two-Vector
reconstruction) - specifically so pi stays consistent with posterior_table
for active_row_error_probabilities (see the comment at that call site
below for why mixing the two models here would be unsound).

WHAT THIS SWEEPS
  - Code parameters: LESS Category 1 ONLY - (n, k, q) = (252, 126, 127),
    not a sweep over sizes (see representation_noise_comparison.ipynb in
    strategies/07_list_based_prediction_and_repair/ for the sweep that
    varies n and q instead).
  - Noise: the same 16-combo alpha x beta grid as
    planted_codeword_repair_test_search_tree.py - alpha in {0.005, 0.01,
    0.015, 0.02} x beta in {0.05, 0.1, 0.15, 0.2}.
  - posterior_repair_radius's target failure probability delta, the same
    three values - DELTAS = [0.05, 0.15, 0.3] - driving the departure
    radius r (shared by all three algorithms: r directly for the search
    tree, tau = 2 * r for both Prange variants, per Corollary 1).
  - Representation: 'monomial_based' and 'list_based' (NOT
    'list_based_naive' - that representation exists specifically to
    stress-test the whole-matrix pipeline's tolerance to scattered,
    non-monomial noise, which is a different question from "which repair
    algorithm is best", so it's left out of this comparison).
  - 2 seeds per (alpha, beta, delta, representation) grid point.

16 (alpha, beta) combos x 3 deltas x 2 representations x 2 seeds = 192
instances, x 3 algorithms = 576 algorithm-runs total.

WHY THE PRANGE ALGORITHMS MAY OFTEN FAIL AT THIS SCALE (this is an
expected, meaningful result, not a bug): a single Prange trial's success
probability falls off steeply as the decoding radius tau grows, and at
n=252 with tau = 2r possibly well above a handful (see the long-runtime
discussion in planted_codeword_repair_test_search_tree.py's medium_test()
for how large r can get at delta=0.05), a plain or lightly-biased
information-set guess essentially never avoids every error position
within PRANGE_MAX_TRIALS trials. A 'failed' outcome for 'naive_prange' or
'guided_prange' under those conditions IS the finding - it's exactly the
comparison this script exists to make.

CHECKPOINTING: keeps runs/less_scale_repair_comparison_completed.json
(shared across runs of this script - delete it to force a full re-run), keyed by
(n, k, q, alpha, beta, delta, representation, seed), so an interrupted
sweep can simply be re-run to pick up where it left off. Unlike
strategies/06 and 08's sweeps, this script does NOT save a full .sobj
per run (3x the algorithm-runs per instance would mean 3x the disk
churn for data this script doesn't need) - RESULTS_CSV is the only
output, with one row per (instance, algorithm).

Using SageMath. Run with (from Code/, so the sibling modules import
correctly):
    sage tests/less_scale_repair_algorithm_comparison.py quick    # 2-instance smoke test first
    sage tests/less_scale_repair_algorithm_comparison.py          # full 192-instance sweep
"""
import csv
import json
import math
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'core'))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'strategies', '05_full_parameter_sweep'))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'strategies', '06_planted_codeword_repair_isolation'))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'strategies', '07_list_based_prediction_and_repair'))

from sage.all import GF, set_random_seed

from instances_generator import obtain_parity_check_matrix
from LEP_prediction_and_repair_v2 import (
    compute_posterior_table_exact,
    compute_posterior_table_list_based,
    monomial_approximation,
    predict_image,
    support,
    active_error_set,
    induced_sd_repair,
    posterior_aware_prange_repair,
    set_verbose,
)
from structured_repair_search_tree import (
    build_row_domains,
    build_word_from_choice,
    RowEnumerationIterator,
)
from list_based_row_domains import (
    compute_channel_posteriors_list_based,
    build_row_domains_list_based,
)
from posterior_repair_radius import active_row_error_probabilities, posterior_repair_radius
from run_lep_experiments import gilbert_varshamov_bound

# Reused unchanged - see planted_codeword_repair_test_search_tree.py's own
# module docstring for why none of the planted-row construction or
# instance-generation logic depends on which repair algorithm is later
# tested against the resulting instance.
from planted_codeword_repair_test import build_generator_with_planted_low_weight_row
from planted_codeword_repair_test import generate_noisy_LCE_instance_from_G1
from planted_codeword_repair_test_list_based import generate_noisy_LCE_instance_from_G1_list_based

set_verbose(False)  # flip to True for per-step progress prints while debugging

RUNS_DIR = 'runs'
COMPLETED_MANIFEST = os.path.join(RUNS_DIR, 'less_scale_repair_comparison_completed.json')
RESULTS_CSV = os.path.join(RUNS_DIR, 'less_scale_repair_algorithm_comparison.csv')

# LESS's actual NIST Category 1 parameters - see run_lep_experiments.py's
# comment for the full LESS category table and why q=127 / k/n=1/2.
LESS_N, LESS_K, LESS_Q = 252, 126, 127

ALPHAS = [0.005, 0.01, 0.015, 0.02]   # Pr[bit 0 -> 1]
BETAS = [0.05, 0.1, 0.15, 0.2]        # Pr[bit 1 -> 0]
ALPHA_BETA_COMBOS = [(a, b) for a in ALPHAS for b in BETAS]  # 16 combos, same grid
                                                               # as planted_codeword_repair_test_search_tree.py

DELTAS = [0.05, 0.15, 0.3]
SEEDS = [1, 2]  # 2 seeds per (alpha, beta, delta, representation) grid point

REPRESENTATIONS = ['monomial_based', 'list_based']
ALGORITHMS = ['search_tree', 'guided_prange', 'naive_prange']

WEIGHT_FACTOR = 1.1  # multiplies the GV bound, matching every other script here

# Size-dependent candidate budget L (shared as the search tree's per-row
# budget AND posterior_aware_prange_repair's K_B), using the same formula
# planted_codeword_repair_test_search_tree.py anchors at this exact tier:
# L(n, q) = max(L_MIN, ceil(0.8 * sqrt(n * (q - 1)))) ~= 143 at
# (n, q) = (252, 127). Computed once below since n, q are fixed here.
L_MIN = 20
L_SCALE = 0.8


def budgets_for(n, q):
    return max(L_MIN, math.ceil(L_SCALE * math.sqrt(n * (q - 1))))


BUDGETS_L = budgets_for(LESS_N, LESS_Q)
V_MAX_POPS = 300_000       # search tree's hard pop cap per run
PRANGE_MAX_TRIALS = 50_000  # trial cap for BOTH posterior_aware_prange_repair
                             # and induced_sd_repair - see the module
                             # docstring for why a 'failed' outcome at this
                             # budget is itself a meaningful result, not a
                             # sign of a bug.

FIELDNAMES = [
    'n', 'k', 'q', 'alpha', 'beta', 'delta', 'representation', 'seed', 'algorithm',
    'budgets', 'v_max', 'prange_max_trials', 'target_weight', 'gv_bound',
    'r', 'r_v', 'tau', 'mean_p_err', 'max_p_err', 'visited', 'outcome', 'elapsed_s',
]


def _load_completed():
    if not os.path.exists(COMPLETED_MANIFEST):
        return set()
    with open(COMPLETED_MANIFEST) as f:
        rows = json.load(f)
    return {tuple(row) for row in rows}


def _mark_completed(key):
    os.makedirs(RUNS_DIR, exist_ok=True)
    completed = _load_completed()
    completed.add(tuple(key))
    with open(COMPLETED_MANIFEST, 'w') as f:
        json.dump(sorted(completed), f, indent=2)


# ---------------------------------------------------------------------------
# One instance, all three algorithms.
# ---------------------------------------------------------------------------

def run_instance(n, k, q, alpha, beta, delta, representation, seed,
                  weight_factor=WEIGHT_FACTOR, budgets=BUDGETS_L,
                  v_max=V_MAX_POPS, prange_max_trials=PRANGE_MAX_TRIALS,
                  label="", progress_every=None, algorithms=ALGORITHMS):
    """
    Plants a low-weight codeword v0, leaks the secret monomial under the
    requested representation, builds Q_hat/S/posterior_table/the departure
    radius r ONCE, then runs all three REPAIR ALGORITHMS against the
    SAME predicted word w_tilde = v0 * Q_hat, so the only thing varying
    between the three result rows this returns is the repair algorithm
    itself.

    :param n, k, q: code and field parameters (LESS Category 1 in every
        caller in this file - see the module docstring)
    :param alpha, beta: bit-flip channel parameters
    :param delta: posterior_repair_radius's target failure probability -
        drives r (shared by all three algorithms: directly for the search
        tree, via tau = 2 * r for both Prange variants)
    :param representation: 'monomial_based' or 'list_based'
    :param seed: fixed Sage random seed
    :param weight_factor: multiplies the Gilbert-Varshamov bound to get
        the planted codeword's exact target weight
    :param budgets: the search tree's per-row candidate budget L, reused
        as posterior_aware_prange_repair's K_B (both are "how many
        posterior-favored alternatives to keep/avoid per active row")
    :param v_max: pop cap passed to the search tree's RowEnumerationIterator
    :param prange_max_trials: trial cap passed to BOTH Prange-based
        algorithms
    :param label: a short string printed before this instance's output
    :param progress_every: forwarded to ALL THREE algorithms - search_tree's
        RowEnumerationIterator.next_candidate (every `progress_every` pops),
        guided_prange's posterior_aware_prange_repair, and naive_prange's
        induced_sd_repair/prange_isd (every `progress_every` trials for the
        latter two). Each prints its own heartbeat line (elapsed time,
        rate, and either queue/depth info or the best error weight seen so
        far) tagged with its own algorithm name, so it's clear which one is
        printing. None (the default, used by the full grid sweep in
        main()) prints nothing extra - this is meant for watching ONE
        slow/stuck instance from the single-instance notebook, not for the
        sweep.
    :param algorithms: which of ALGORITHMS to actually run, as a
        subset/reordering of ['search_tree', 'guided_prange',
        'naive_prange'] - e.g. ['guided_prange', 'naive_prange'] to skip
        the search tree entirely (it isn't even built: the
        build_row_domains[_list_based] call and RowEnumerationIterator
        are only reached if 'search_tree' is in this list), which also
        means no crash/memory risk from it. Defaults to all three, in
        the order guided_prange, naive_prange, search_tree regardless of
        this list's own order (see the module docstring note by the
        algorithm blocks below for why search_tree always runs last).
    :return: one result dict per entry of `algorithms` actually run,
        each matching FIELDNAMES
    """
    set_random_seed(seed)
    F = GF(q)
    print(f"\n{'=' * 70}\n{label} n={n} k={k} q={q} alpha={alpha} beta={beta} "
          f"delta={delta} [{representation}] seed={seed} L={budgets}\n{'=' * 70}")

    gv_bound = gilbert_varshamov_bound(n, k, q)
    target_weight = max(1, round(gv_bound * weight_factor))
    print(f"  GV bound: {gv_bound}; planted target_weight = {target_weight}")

    t0 = time.time()
    G1, v0 = build_generator_with_planted_low_weight_row(n, k, q, target_weight)
    print(f"  planted-row generator matrix built ({time.time() - t0:.2f}s); "
          f"v0 weight = {v0.hamming_weight()}")

    t0 = time.time()
    perm_posteriors = scale_posteriors = None
    if representation == 'monomial_based':
        G2, Q, Q_noisy = generate_noisy_LCE_instance_from_G1(G1, q, alpha, beta, is_monomial=True)
        posterior_table = compute_posterior_table_exact(Q_noisy, n, q, alpha, beta, is_permutation=False)
    elif representation == 'list_based':
        G2, Q, permutation, values, noisy_permutation, noisy_values = \
            generate_noisy_LCE_instance_from_G1_list_based(G1, q, alpha, beta, is_monomial=True)
        posterior_table = compute_posterior_table_list_based(
            noisy_permutation, noisy_values, n, q, alpha, beta, is_permutation=False
        )
        # The two channels separately - needed by build_row_domains_list_based
        # (the search tree's domain construction) only. Q_hat/S/pi below are
        # STILL built from the folded posterior_table above, not from these -
        # see the module docstring for why mixing the two reconstruction
        # models here would make active_row_error_probabilities unsound
        # (it needs pi to index into the SAME posterior_table it's given).
        perm_posteriors, scale_posteriors = compute_channel_posteriors_list_based(
            noisy_permutation, noisy_values, n, q, alpha, beta, is_permutation=False
        )
    else:
        raise ValueError(f"unknown representation: {representation!r}")

    Q_hat, S, D_loc, pi = monomial_approximation(posterior_table, F)
    rows_full = sum(1 for i in range(n) if list(Q_hat[i]) == list(Q[i]))
    print(f"  [{representation}] instance generated, Q_hat built "
          f"({time.time() - t0:.2f}s); {rows_full}/{n} rows exactly correct")

    H2 = obtain_parity_check_matrix(G2)
    v = v0
    A = support(v)

    # Ground-truth diagnostic ONLY - never fed into r, exactly as in
    # planted_codeword_repair_test_search_tree.py.
    r_v = len(active_error_set(v, Q, Q_hat))

    p_err = active_row_error_probabilities(posterior_table, pi, A)
    r, pmf = posterior_repair_radius(list(p_err.values()), delta=delta)
    mean_p_err = sum(p_err.values()) / len(p_err) if p_err else 0.0
    max_p_err = max(p_err.values()) if p_err else 0.0
    tau = 2 * r

    print(f"  posterior_repair_radius: r = {r} (delta = {delta}, mean p_err = {mean_p_err:.4f}, "
          f"max p_err = {max_p_err:.4f}) | ground-truth r_v = {r_v} (diagnostic only) "
          f"| |Supp(v)| = {len(A)}, L = {budgets}, tau = {tau}")

    w_tilde = predict_image(v, Q_hat)
    s = H2 * w_tilde

    base_params = {
        'n': n, 'k': k, 'q': q, 'alpha': alpha, 'beta': beta, 'delta': delta,
        'representation': representation, 'seed': seed,
        'budgets': budgets, 'v_max': v_max, 'prange_max_trials': prange_max_trials,
        'target_weight': target_weight, 'gv_bound': gv_bound,
        'r': r, 'r_v': r_v, 'tau': tau, 'mean_p_err': mean_p_err, 'max_p_err': max_p_err,
    }
    rows = []

    # Run order: both Prange variants first, search_tree LAST. All three are
    # still run against the identical instance/w_tilde/r/tau either way (the
    # comparison itself doesn't depend on order) - but search_tree's queue
    # can grow unboundedly and crash the process on some (alpha, beta, delta)
    # combinations (see less_scale_single_instance_comparison.ipynb usage
    # notes), while both Prange variants are hard-bounded by prange_max_trials
    # and finish quickly. Running them first means a search_tree crash never
    # costs you the Prange results for this instance too.

    # --- guided_prange: posterior_aware_prange_repair (Algorithm 12) ---
    if 'guided_prange' in algorithms:
        t0 = time.time()
        w = posterior_aware_prange_repair(w_tilde, v, H2, Q_hat, S, k, tau,
                                           K_B=budgets, max_trials=prange_max_trials,
                                           progress_every=progress_every)
        elapsed = time.time() - t0
        outcome = 'failed' if w is None else ('correct' if w == v * Q else 'wrong')
        print(f"  [guided_prange] {outcome} ({elapsed:.2f}s)")
        rows.append({**base_params, 'algorithm': 'guided_prange', 'visited': '',
                     'outcome': outcome, 'elapsed_s': elapsed})

    # --- naive_prange: induced_sd_repair (Algorithm 6), no posterior guidance at all ---
    if 'naive_prange' in algorithms:
        t0 = time.time()
        w = induced_sd_repair(w_tilde, v, H2, tau, max_trials=prange_max_trials,
                              progress_every=progress_every)
        elapsed = time.time() - t0
        outcome = 'failed' if w is None else ('correct' if w == v * Q else 'wrong')
        print(f"  [naive_prange] {outcome} ({elapsed:.2f}s)")
        rows.append({**base_params, 'algorithm': 'naive_prange', 'visited': '',
                     'outcome': outcome, 'elapsed_s': elapsed})

    # --- search_tree: structured_sd_repair_bestfirst (Section 5 best-first search) ---
    if 'search_tree' in algorithms:
        t0 = time.time()
        if representation == 'list_based':
            domains = build_row_domains_list_based(v, A, perm_posteriors, scale_posteriors, Q_hat, H2, F, budgets)
        else:
            domains = build_row_domains(v, A, posterior_table, Q_hat, H2, F, budgets)
        active_order = sorted(A)
        it = RowEnumerationIterator(active_order, domains, s, r, v_max=v_max)
        result = it.next_candidate(build_word=lambda choice: build_word_from_choice(v, choice, n, F),
                                    progress_every=progress_every)
        elapsed = time.time() - t0

        if result == 'Limit':
            outcome = 'failed_limit'
        elif result == 'Exhausted':
            outcome = 'failed_exhausted'
        else:
            _choice, w, g = result
            outcome = 'correct' if w == v * Q else 'wrong'
        print(f"  [search_tree] {outcome} ({elapsed:.2f}s, visited={it.visited})")
        rows.append({**base_params, 'algorithm': 'search_tree', 'visited': it.visited,
                     'outcome': outcome, 'elapsed_s': elapsed})

    return rows


def main():
    combos = [
        (alpha, beta, delta, representation, seed)
        for (alpha, beta) in ALPHA_BETA_COMBOS
        for delta in DELTAS
        for representation in REPRESENTATIONS
        for seed in SEEDS
    ]
    completed = _load_completed()
    write_header = not os.path.exists(RESULTS_CSV)
    print(f"Total instances: {len(combos)} ({len(combos) * len(ALGORITHMS)} algorithm-runs); "
          f"already completed: {len(completed)}; L={BUDGETS_L}")

    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(RESULTS_CSV, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()

        for idx, (alpha, beta, delta, representation, seed) in enumerate(combos, start=1):
            key = (LESS_N, LESS_K, LESS_Q, alpha, beta, delta, representation, seed)
            if key in completed:
                continue

            rows = run_instance(
                n=LESS_N, k=LESS_K, q=LESS_Q, alpha=alpha, beta=beta, delta=delta,
                representation=representation, seed=seed,
                label=f"[{idx}/{len(combos)}, LESS Category 1, repair-algorithm comparison]",
            )
            for row in rows:
                writer.writerow(row)
            f.flush()
            _mark_completed(key)

    print(f"\nSweep finished. Results in: {RESULTS_CSV}")


def quick_check():
    """
    A 2-instance smoke test (one per representation, middle delta, the
    first (alpha, beta) combo, seed=1) - run this FIRST, before main()'s
    full 192-instance sweep, to confirm the pipeline works end to end for
    BOTH representations and to get a feel for actual wall-clock time
    (especially how long the two Prange algorithms take to exhaust
    PRANGE_MAX_TRIALS when they fail) before committing to the full sweep.
    """
    alpha, beta = ALPHA_BETA_COMBOS[0]
    delta = DELTAS[1]
    for representation in REPRESENTATIONS:
        run_instance(
            n=LESS_N, k=LESS_K, q=LESS_Q, alpha=alpha, beta=beta, delta=delta,
            representation=representation, seed=1,
            label="[quick_check]",
        )


if __name__ == "__main__":
    # Run `sage tests/less_scale_repair_algorithm_comparison.py quick` for
    # the 2-instance smoke check; any other/no argument runs the full sweep.
    if len(sys.argv) > 1 and sys.argv[1] == 'quick':
        quick_check()
    else:
        main()
