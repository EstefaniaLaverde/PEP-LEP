"""
run_selector_comparison.py  (code/experiments/5_9_selector_comparison/)

Measurement-only comparison (no decoding) of the two error-region selectors
of Section 4.x / thesis Section 5.3.5.2:

  marginal     Algorithm 15, K_B = 1 (the selector used in 5.6 and 5.7)
  assignment   Algorithm 16, assignment-consistent selector, with
               L in L_VALUES retained assignments (one Murty search with
               max(L_VALUES), reused for the smaller L) and three budgets:
                 pred     M_B = |A|                      (essentially B_pred)
                 matched  M_B = |B_marg|                 (same size as the marginal region)
                 cap      M_B = n - k                    (largest region the min-overlap sampler can avoid)

For every instance of exp_common.build_instance (the SAME instances as
instance_statistics and 5.6/5.7: same secret, leakage, approximation and
planted codeword for a given (n, channel, representation, seed)) and every
selector configuration it records

  nu = |B|, u = |B cap Supp(e*)|, eps = wt(e*), missed = eps - u,
  covered_all = [u = eps], fits = [nu <= n - k],
  log2 P_avoid for the minimum-overlap and the weighted sampler
  (Propositions of Section 5.3.5.6, at the true nu, u, eps),
  and the selector time.

Presets (same grid as instance_statistics):
  smoke   n in {16, 32}, 4 channels, 1 seed           (a minute: check that everything runs)
  main    n in {32, 64, 124, 252}, q = 127, ALL_CHANNELS (38), both representations, 10 seeds

Usage (SageMath's Python):
    sage -python run_selector_comparison.py --preset smoke
    sage -python run_selector_comparison.py --preset main [--shard 0/5]
Resumes automatically (keys already in a results CSV are skipped).
Then: python3 analyze_selector_comparison.py --preset main
"""
import argparse
import math
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import exp_common as ec  # noqa: E402
from LEP_prediction_and_repair_v2 import (  # noqa: E402
    log2_p_avoid_min_overlap,
    log2_p_avoid_weighted,
    prediction_error_statistics,
)
from assignment_error_region import (  # noqa: E402
    k_best_injective_assignments,
    assignment_consistent_error_region,
)

RESULTS_DIR = os.path.join(_THIS_DIR, 'results')
L_VALUES = [5, 20]
BUDGETS = ['pred', 'matched', 'cap']

PRESETS = {
    'smoke': dict(ns=[16, 32], q=127, channels=['sym_p0.01', 'asym_a0.005_b0.05', 'zA0_b0.05', 'zB0_a0.005'],
                  seeds=[1]),
    'main': dict(ns=[32, 64, 124, 252], q=127, channels=[c[0] for c in ec.ALL_CHANNELS],
                 seeds=list(range(1, 11))),
}

FIELDS = ['n', 'k', 'q', 'w', 'channel', 'family', 'alpha', 'beta', 'representation', 'seed',
          'selector', 'L', 'budget', 'M_B', 'n_assignments', 't_active', 'r_v',
          'eps', 'nu', 'u', 'missed', 'covered_all', 'fits',
          'log2_p_min_overlap', 'log2_p_weighted', 't_select_s', 'sage_version']
KEY_FIELDS = ['n', 'q', 'channel', 'representation', 'seed']


def record(inst, selector, L, budget, M_B, n_assign, B, t_sel):
    n, k = inst['n'], inst['k']
    st = prediction_error_statistics(inst['w_tilde'], inst['w_true'], B)
    eps, nu, u = st['eps'], st['nu'], st['u']
    lp_min = log2_p_avoid_min_overlap(n, k, nu, u, eps)
    lp_w = log2_p_avoid_weighted(n, k, nu, u, eps, ec.ETA)
    rec = {key: inst[key] for key in ['n', 'k', 'q', 'w', 'channel', 'family', 'alpha', 'beta',
                                      'representation', 'seed']}
    rec.update({'selector': selector, 'L': L, 'budget': budget, 'M_B': M_B, 'n_assignments': n_assign,
                't_active': len(inst['A']), 'r_v': inst['truth']['r_v'],
                'eps': eps, 'nu': nu, 'u': u, 'missed': eps - u, 'covered_all': int(u == eps),
                'fits': int(nu <= n - k),
                'log2_p_min_overlap': lp_min if math.isfinite(lp_min) else '-inf',
                'log2_p_weighted': lp_w if math.isfinite(lp_w) else '-inf',
                't_select_s': t_sel, 'sage_version': ec.sage_version()})
    return rec


def run(preset, shard, dry_run=False):
    cfg = PRESETS[preset]
    suffix = '' if shard == (0, 1) else f'_shard{shard[0]}of{shard[1]}'
    out_csv = os.path.join(RESULTS_DIR, f'{preset}_selectors{suffix}.csv')
    items = [(n, ch, rep, seed) for n in cfg['ns'] for ch in cfg['channels']
             for rep in ec.REPRESENTATIONS for seed in cfg['seeds']]
    items = ec.select_shard(items, shard)
    print(f"[selector_comparison] preset={preset} shard={shard} items={len(items)} -> {out_csv}", flush=True)
    if dry_run:
        for it in items[:10]:
            print('  ', it)
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = ec.completed_keys_any(os.path.join(RESULTS_DIR, f'{preset}_selectors*.csv'), KEY_FIELDS)
    out = ec.CsvAppender(out_csv, FIELDS)
    q = cfg['q']
    t_start = time.time()
    try:
        for idx, (n, ch_label, rep, seed) in enumerate(items, start=1):
            if (str(n), str(q), ch_label, rep, str(seed)) in done:
                continue
            channel = ec.CHANNELS_BY_LABEL[ch_label]
            inst = ec.build_instance(n, q, channel, rep, seed, build_code=False)
            A = list(inst['A'])
            pi_hat = inst['approx']['pi_hat']
            S = inst['approx']['S']
            k = inst['k']

            # marginal selector (K_B = 1): the region already built by exp_common
            B_marg = set(inst['B'])
            out.write(record(inst, 'marginal', '', 'K_B=1', '', '', B_marg, inst['times']['t_B_s']))

            # assignment-consistent selector: one Murty search, reused for every L and M_B
            t0 = time.time()
            S_float = [[float(x) for x in S[i]] for i in range(n)]
            assignments = k_best_injective_assignments([S_float[i] for i in A], max(L_VALUES))
            t_search = time.time() - t0
            budgets = {'pred': len(A), 'matched': len(B_marg), 'cap': n - k}
            for L in L_VALUES:
                for b in BUDGETS:
                    t1 = time.time()
                    B, _rho = assignment_consistent_error_region(A, pi_hat, S_float, L, budgets[b],
                                                                 assignments=assignments)
                    t_sel = t_search * (L / max(L_VALUES)) + (time.time() - t1)
                    out.write(record(inst, 'assignment', L, b, budgets[b], min(L, len(assignments)), B, t_sel))
            print(f"  [{idx}/{len(items)}] n={n} {ch_label} {rep} seed={seed} |A|={len(A)} "
                  f"murty={t_search:.1f}s elapsed={time.time() - t_start:.0f}s", flush=True)
    finally:
        out.close()
    print(f"[selector_comparison] shard {shard} DONE in {time.time() - t_start:.0f}s", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', choices=sorted(PRESETS), required=True)
    ap.add_argument('--shard', default=None, help="i/N: run only every N-th work item, starting at i")
    ap.add_argument('--dry-run', action='store_true', help="print the grid and exit")
    args = ap.parse_args()
    run(args.preset, ec.parse_shard(args.shard), args.dry_run)
