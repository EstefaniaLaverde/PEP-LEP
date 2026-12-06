"""
run_repair_comparison.py  (code/experiments/5_6_measured_repair/)

Driver for Sections 5.6 (measured repair: guided Prange vs structured
tree, with naive Prange as reference) and 5.7 (recoveries of equivalent
pairs at the parameters of LESS, guided Prange only).

Every algorithm receives the SAME induced syndrome decoding instance
(exp_common.build_instance: same planted v, same secret Q, same leakage,
same Q_hat), the same r_max (delta = DELTA_REPAIR), the same radius
tau = 2 r_max for the two Prange variants, and the same wall-clock limit.

Algorithms
  guided_prange  posterior_aware_prange_repair, marginal selector with K_B = 1,
                 minimum-overlap sampler (Algorithm 19)
  (both Prange variants use the kernel safety net, ec.KERNEL_FALLBACK: a singular
   H'_J is solved by taking the minimum-weight solution over its kernel)
  weighted_prange  posterior_aware_prange_repair with the same B but the weighted sampler
                 (Proposition 4.9), penalty eta = ec.ETA on the coordinates of B
  naive_prange   induced_sd_repair with uniform information sets (Algorithm 6)
  search_tree    structured_sd_repair best-first search (RowEnumerationIterator),
                 departure radius r_max, per-row budget L = tree_budget(n, q)

Recorded per (instance, algorithm), see FIELDS:
  outcome in {correct, wrong (= false positive: a codeword of C' of weight w
  that is not vQ), failed_trials, failed_time, failed_limit, failed_exhausted};
  trials / rank-deficient trials / rejected candidates (Prange), visited
  states (tree); times of every stage; eps, nu, u, r(v), r_max, tau; and the
  predicted log2 success probability per trial of both Prange variants
  (Proposition 4.8 evaluated at the true (nu, u, eps), times the
  invertibility heuristic), to compare against the observed 1 / trials.

Presets
  smoke  n in {16, 32}, 2 channels, 1 seed, all algorithms, 60 s limit (a few minutes)
  5.6    n in {16, 32, 64, 124, 252}, REPAIR_CHANNELS (38 channels: 3 symmetric, the 5 x 5
         asymmetric grid, 5 + 5 Z-channels), both representations;
         guided_prange and weighted_prange for every n; naive_prange for n <= 124;
         search_tree for n <= 64;
         10 seeds for n <= 32, 5 seeds for n >= 64; time limit per algorithm
         60 / 120 / 300 / 600 / 600 s for n = 16 / 32 / 64 / 124 / 252
  5.7    n = 252, REPAIR_CHANNELS at low noise (see LESS_CHANNELS), both
         representations, guided_prange and weighted_prange only, 20 seeds, 1800 s limit

Usage (SageMath's Python):
    sage -python run_repair_comparison.py --preset smoke
    sage -python run_repair_comparison.py --preset 5.6 [--shard 0/4] [--time-limit 300]
    sage -python run_repair_comparison.py --preset 5.7 [--shard 0/4]
Optional overrides: --n 64 124, --channels sym_p0.01 asym_a0.005_b0.05, --seeds 1 2 3,
--algorithms guided_prange naive_prange, --representations list_based, --time-limit 120.

Infeasible runs. A Prange variant cannot return vQ when eps > tau, and the
tree cannot when r(v) > r_max. By default such runs are not executed and are
recorded with outcome 'infeasible' (saving the full time limit). They could
only produce false positives; pass --run-infeasible to execute them anyway.
Resumes automatically (skips (instance, algorithm) pairs already in the CSV).
"""
import argparse
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import exp_common as ec  # noqa: E402
from LEP_prediction_and_repair_v2 import (  # noqa: E402
    induced_sd_repair,
    posterior_aware_prange_repair,
    log2_p_avoid_min_overlap,
    log2_p_avoid_weighted,
    log2_p_invertible,
)
from structured_repair_search_tree import (  # noqa: E402
    build_row_domains,
    build_word_from_choice,
    RowEnumerationIterator,
)
from list_based_row_domains import build_row_domains_list_based  # noqa: E402

RESULTS_DIR = os.path.join(_THIS_DIR, 'results')
LESS_RESULTS_DIR = os.path.join(_THIS_DIR, '..', '5_7_less_recoveries', 'results')   # preset 5.7 writes here
ALGORITHMS = ['guided_prange', 'weighted_prange', 'naive_prange', 'search_tree']
PRANGE_ALGORITHMS = ['guided_prange', 'weighted_prange', 'naive_prange']
TREE_V_MAX = 2_000_000          # hard cap on popped states (memory guard), on top of the time limit
PRANGE_MAX_TRIALS = 10 ** 9     # effectively unbounded: the time limit is the binding constraint

# Low-noise end of the grid; revise after 5.5 shows where the repair is feasible at n = 252.
LESS_CHANNELS = ['sym_p0.001', 'sym_p0.01', 'asym_a0.001_b0.01', 'asym_a0.005_b0.01', 'asym_a0.001_b0.05',
                 'asym_a0.005_b0.05', 'zA0_b0.01', 'zA0_b0.05', 'zB0_a0.001', 'zB0_a0.005']

PRESETS = {
    'smoke': dict(ns=[16, 32], channels=['sym_p0.01', 'asym_a0.005_b0.05', 'zA0_b0.05'], seeds={16: [1], 32: [1]},
                  algorithms={16: ALGORITHMS, 32: ALGORITHMS}, time_limit={16: 60, 32: 60}),
    '5.6': dict(ns=[16, 32, 64, 124, 252], channels=[c[0] for c in ec.REPAIR_CHANNELS],
                seeds={16: range(1, 11), 32: range(1, 11), 64: range(1, 6), 124: range(1, 6), 252: range(1, 6)},
                algorithms={16: ALGORITHMS, 32: ALGORITHMS, 64: ALGORITHMS,
                            124: ['guided_prange', 'weighted_prange', 'naive_prange'],
                            252: ['guided_prange', 'weighted_prange']},
                time_limit={16: 60, 32: 120, 64: 300, 124: 600, 252: 600}),
    '5.7': dict(ns=[252], channels=LESS_CHANNELS, seeds={252: range(1, 21)},
                algorithms={252: ['guided_prange', 'weighted_prange']}, time_limit={252: 1800}),
}

FIELDS = [
    'preset', 'n', 'k', 'q', 'w', 'd_gv', 'channel', 'family', 'alpha', 'beta', 'representation', 'seed',
    'algorithm', 'eta', 'outcome', 'delta', 'r_max', 'tau', 'r_v', 'rv_le_rmax', 'eps', 'eps_le_tau', 'nu', 'u', 'K_B',
    'L_budget', 'rows_correct', 'trials', 'rank_deficient', 'kernel_solves', 'rejected', 'best_weight', 'visited',
    'log2_p_trial_pred', 'expected_trials_pred', 'time_limit_s',
    't_leak_posterior_s', 't_approx_s', 't_code_s', 't_rmax_s', 't_B_s', 't_domains_s', 't_repair_s', 't_total_s',
    'sage_version',
]
KEY_FIELDS = ['n', 'q', 'channel', 'representation', 'seed', 'algorithm']


def _outcome_from_word(w, inst):
    return 'correct' if w == inst['w_true'] else 'wrong'


def run_guided(inst, tau, time_limit, sampler='min_overlap', eta=ec.ETA):
    stats = {}
    t0 = time.time()
    w = posterior_aware_prange_repair(inst['w_tilde'], inst['v'], inst['code']['H2'], inst['approx']['Q_hat'],
                                      inst['approx']['S'], inst['k'], tau, K_B=ec.K_B, B=inst['B'],
                                      max_trials=PRANGE_MAX_TRIALS, stats=stats, time_limit_s=time_limit,
                                      kernel_fallback=ec.KERNEL_FALLBACK, sampler=sampler, eta=eta)
    t = time.time() - t0
    if w is not None:
        outcome = _outcome_from_word(w, inst)
    else:
        outcome = 'failed_time' if stats.get('stopped') == 'time_limit' else 'failed_trials'
    n, k, tr = inst['n'], inst['k'], inst['truth']
    if sampler == 'weighted':
        lp = log2_p_avoid_weighted(n, k, tr['nu'], tr['u'], tr['eps'], eta)
    else:
        lp = log2_p_avoid_min_overlap(n, k, tr['nu'], tr['u'], tr['eps'])
    lp += log2_p_invertible(inst['q'], n - k)
    return outcome, t, stats, lp


def run_naive(inst, tau, time_limit):
    stats = {}
    t0 = time.time()
    w = induced_sd_repair(inst['w_tilde'], inst['v'], inst['code']['H2'], tau, max_trials=PRANGE_MAX_TRIALS,
                          stats=stats, time_limit_s=time_limit, kernel_fallback=ec.KERNEL_FALLBACK)
    t = time.time() - t0
    if w is not None:
        outcome = _outcome_from_word(w, inst)
    else:
        outcome = 'failed_time' if stats.get('stopped') == 'time_limit' else 'failed_trials'
    n, k, tr = inst['n'], inst['k'], inst['truth']
    lp = log2_p_avoid_min_overlap(n, k, 0, 0, tr['eps']) + log2_p_invertible(inst['q'], n - k)
    return outcome, t, stats, lp


def run_tree(inst, r, time_limit):
    approx, n, F = inst['approx'], inst['n'], inst['F']
    H2, v, A = inst['code']['H2'], inst['v'], inst['A']
    L = ec.tree_budget(n, inst['q'])
    t0 = time.time()
    if approx['representation'] == 'monomial_based':
        domains = build_row_domains(v, A, approx['posterior_table'], approx['Q_hat'], H2, F, L)
    else:
        perm_post = [[approx['p_perm'][i].get(j, 0.0) for j in range(n)] for i in range(n)]
        domains = build_row_domains_list_based(v, A, perm_post, approx['p_scale'], approx['Q_hat'], H2, F, L)
    t_domains = time.time() - t0
    s = H2 * inst['w_tilde']
    t0 = time.time()
    remaining = None if time_limit is None else max(1.0, time_limit - t_domains)
    it = RowEnumerationIterator(sorted(A), domains, s, r, v_max=TREE_V_MAX, time_limit_s=remaining)
    result = it.next_candidate(build_word=lambda choice: build_word_from_choice(v, choice, n, F))
    t = time.time() - t0
    if result == 'Limit':
        outcome = 'failed_limit'
    elif result == 'Exhausted':
        outcome = 'failed_exhausted'
    elif result == 'Timeout':
        outcome = 'failed_time'
    else:
        outcome = _outcome_from_word(result[1], inst)
    return outcome, t, {'visited': it.visited}, t_domains


def base_record(preset, inst, delta, r_max, tau, time_limit):
    tr = inst['truth']
    rec = {key: inst[key] for key in ['n', 'k', 'q', 'w', 'd_gv', 'channel', 'family', 'alpha', 'beta',
                                      'representation', 'seed']}
    rec.update({
        'preset': preset, 'delta': delta, 'r_max': r_max, 'tau': tau, 'r_v': tr['r_v'],
        'rv_le_rmax': int(tr['r_v'] <= r_max), 'eps': tr['eps'], 'eps_le_tau': int(tr['eps'] <= tau),
        'nu': tr['nu'], 'u': tr['u'], 'K_B': ec.K_B, 'L_budget': ec.tree_budget(inst['n'], inst['q']),
        'rows_correct': inst['approx']['rows_correct'], 'time_limit_s': time_limit,
        'sage_version': ec.sage_version(),
    })
    rec.update(inst['times'])
    return rec


def run(preset, shard, overrides, dry_run=False):
    cfg = dict(PRESETS[preset])
    ns = overrides.n or cfg['ns']
    channels = overrides.channels or cfg['channels']
    reps = overrides.representations or ec.REPRESENTATIONS
    time_limits = cfg['time_limit']
    delta = overrides.delta
    q = overrides.q

    items = []
    for n in ns:
        seeds = overrides.seeds or list(cfg['seeds'].get(n, range(1, 11)))
        algs = overrides.algorithms or cfg['algorithms'].get(n, ['guided_prange'])
        for ch in channels:
            for rep in reps:
                for seed in seeds:
                    items.append((n, ch, rep, seed, tuple(algs)))
    items = ec.select_shard(items, shard)

    suffix = '' if shard == (0, 1) else f'_shard{shard[0]}of{shard[1]}'
    results_dir = LESS_RESULTS_DIR if preset == '5.7' else RESULTS_DIR
    out_csv = os.path.join(results_dir, f'repair_{preset.replace(".", "_")}{suffix}.csv')
    n_runs = sum(len(it[4]) for it in items)
    def limit_for(n):
        return overrides.time_limit or time_limits.get(n, 600)

    worst = sum(len(it[4]) * limit_for(it[0]) for it in items)
    print(f"[repair] preset={preset} shard={shard} instances={len(items)} algorithm-runs={n_runs} "
          f"time limits={ {n: limit_for(n) for n in ns} } delta={delta} K_B={ec.K_B} -> {out_csv}")
    print(f"[repair] upper bound if every run hit its limit: {worst / 3600:.1f} h "
          f"(real time is much lower: successes are fast and infeasible runs are skipped)")
    if dry_run:
        for it in items[:10]:
            print('  ', it)
        return

    done = ec.completed_keys_any(os.path.join(results_dir, f'repair_{preset.replace(".", "_")}*.csv'), KEY_FIELDS)
    out = ec.CsvAppender(out_csv, FIELDS)
    t_start = time.time()
    try:
        for idx, (n, ch_label, rep, seed, algs) in enumerate(items, start=1):
            todo = [a for a in algs if (str(n), str(q), ch_label, rep, str(seed), a) not in done]
            if not todo:
                continue
            t_inst = time.time()
            inst = ec.build_instance(n, q, ec.CHANNELS_BY_LABEL[ch_label], rep, seed)
            t_build = time.time() - t_inst
            r_max = inst['rmax'][delta] if delta in inst['rmax'] else \
                ec.repair_radius_from_pmf(inst['pmf'], delta)
            tau = 2 * r_max
            time_limit = limit_for(n)
            base = base_record(preset, inst, delta, r_max, tau, time_limit)
            line = []
            # Prange variants first: they are hard-bounded by the time limit; the tree can use more memory.
            for alg in [a for a in ALGORITHMS if a in todo]:
                rec = dict(base, algorithm=alg)
                infeasible = (inst['truth']['r_v'] > r_max) if alg == 'search_tree' else (inst['truth']['eps'] > tau)
                if infeasible and not overrides.run_infeasible:
                    rec.update({'outcome': 'infeasible', 't_repair_s': 0.0, 't_total_s': t_build})
                    out.write(rec)
                    line.append(f"{alg}=infeasible")
                    continue
                if alg == 'guided_prange':
                    outcome, t, st, lp = run_guided(inst, tau, time_limit)
                elif alg == 'weighted_prange':
                    rec['eta'] = overrides.eta
                    outcome, t, st, lp = run_guided(inst, tau, time_limit, sampler='weighted', eta=overrides.eta)
                elif alg == 'naive_prange':
                    outcome, t, st, lp = run_naive(inst, tau, time_limit)
                else:
                    outcome, t, st, t_dom = run_tree(inst, r_max, time_limit)
                    lp = None
                    rec['t_domains_s'] = t_dom
                rec.update({
                    'outcome': outcome, 't_repair_s': t,
                    't_total_s': t_build + t + (rec.get('t_domains_s') or 0.0),
                    'trials': st.get('trials', ''), 'rank_deficient': st.get('rank_deficient', ''),
                    'kernel_solves': st.get('kernel_solves', ''),
                    'rejected': st.get('rejected', ''), 'best_weight': st.get('best_weight', ''),
                    'visited': st.get('visited', ''),
                    'log2_p_trial_pred': '' if lp is None else lp,
                    'expected_trials_pred': '' if lp is None or lp == float('-inf') else 2.0 ** (-lp),
                })
                out.write(rec)
                line.append(f"{alg}={outcome}({t:.1f}s)")
            print(f"  [{idx}/{len(items)}] n={n} {ch_label} {rep} seed={seed} r_v={inst['truth']['r_v']} "
                  f"r_max={r_max} eps={inst['truth']['eps']} nu={inst['truth']['nu']} u={inst['truth']['u']} | "
                  + ' '.join(line) + f" | elapsed={time.time() - t_start:.0f}s", flush=True)
    finally:
        out.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', choices=sorted(PRESETS), required=True)
    ap.add_argument('--shard', default=None, help="i/N: run only every N-th instance, starting at i")
    ap.add_argument('--n', type=int, nargs='+', default=None)
    ap.add_argument('--q', type=int, default=ec.Q_DEFAULT)
    ap.add_argument('--channels', nargs='+', default=None, choices=sorted(ec.CHANNELS_BY_LABEL))
    ap.add_argument('--representations', nargs='+', default=None, choices=ec.REPRESENTATIONS)
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    ap.add_argument('--algorithms', nargs='+', default=None, choices=ALGORITHMS)
    ap.add_argument('--time-limit', type=float, default=None, help="seconds per algorithm and instance")
    ap.add_argument('--delta', type=float, default=ec.DELTA_REPAIR)
    ap.add_argument('--eta', type=float, default=ec.ETA, help="penalty of the weighted sampler (weighted_prange)")
    ap.add_argument('--run-infeasible', action='store_true',
                    help="also run Prange when eps > tau and the tree when r(v) > r_max (false-positive hunting)")
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    run(args.preset, ec.parse_shard(args.shard), args, args.dry_run)
