"""
run_instance_statistics.py  (code/experiments/instance_statistics/)

Measurement-only experiment (no decoding) that feeds three sections:

  5.3  accuracy of the r_max prediction   -> results/<preset>_instances.csv + results/<preset>_rows.csv
  5.4  asymptotic comparison (step 1)     -> eps, nu, u, r(v), r_max, L per instance
  5.5  LESS cost estimate                 -> the same statistics at n = 252 for every weight w

For every (n, w, channel, representation, seed) it builds the instance of
exp_common.build_instance (identical to the one used by the repair
experiments of 5.6/5.7) and records:
  - r(v) (true number of erroneous active rows) and the posterior mean
    sum_i q_i, r_max for every delta in DELTAS;
  - eps = wt(e*), nu = |B|, u = |B cap Supp(e*)| for the marginal selector with K_B = 1;
  - the tree candidate budget L and, optionally (n <= --tree-max-n), the
    mean size of the tree's row domains;
  - one row per active row in *_rows.csv: q_i and whether the row is
    erroneous, for the reliability diagram of 5.3.

Presets:
  smoke        n in {16, 32}, 2 channels, 1 seed               (a minute: check that everything runs)
  main         n in {32, 64, 124, 252}, q = 127, ALL_CHANNELS (38: symmetric, the 5 x 5 asymmetric
               grid ALPHAS x BETAS, both Z-channels), both representations, 10 seeds
  small_q      n in {32, 64, 124}, q = 11, ALL_CHANNELS, both representations, 5 seeds
  less_weights n = 252, w in {94, 96, ..., 126}, FINE_CHANNELS (finer noise grid), both
               representations, 5 seeds
               (no generator matrix is built: only v, Q and the leakage are needed;
                the leakage and the approximation are computed once per seed and
                reused for every w)

Usage (from anywhere, with SageMath's Python):
    sage -python run_instance_statistics.py --preset smoke
    sage -python run_instance_statistics.py --preset main [--shard 0/4]
    sage -python run_instance_statistics.py --preset less_weights [--shard 0/4]

The script resumes automatically: rows already present in the instances CSV
are skipped. With --shard i/N several processes can split the grid; each
writes its own CSV pair (suffix _shard<i>of<N>), and the analysis scripts
read every CSV matching the preset.
"""
import argparse
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import exp_common as ec  # noqa: E402

RESULTS_DIR = os.path.join(_THIS_DIR, 'results')

PRESETS = {
    'smoke': dict(ns=[16, 32], q=127, channels=['sym_p0.01', 'asym_a0.005_b0.05', 'zA0_b0.05', 'zB0_a0.005'], seeds=[1], weights=None),
    'main': dict(ns=[32, 64, 124, 252], q=127, channels=[c[0] for c in ec.ALL_CHANNELS],
                 seeds=list(range(1, 11)), weights=None),
    'small_q': dict(ns=[32, 64, 124], q=11, channels=[c[0] for c in ec.ALL_CHANNELS],
                    seeds=list(range(1, 6)), weights=None),
    'less_weights': dict(ns=[252], q=127, channels=[c[0] for c in ec.FINE_CHANNELS],
                         seeds=list(range(1, 6)), weights=list(range(94, 127, 2))),
}

INSTANCE_FIELDS = (
    ['n', 'k', 'q', 'w', 'd_gv', 'channel', 'family', 'alpha', 'beta', 'representation', 'seed',
     'rows_correct', 't_active', 'r_v', 'mean_r_est']
    + [f'rmax_d{d}' for d in ec.DELTAS]
    + ['K_B', 'eps', 'nu', 'u', 'L_budget', 'L_domain_mean',
       't_leak_posterior_s', 't_approx_s', 't_code_s', 't_rmax_s', 't_B_s', 't_domains_s', 'sage_version']
)
ROW_FIELDS = ['n', 'q', 'w', 'channel', 'representation', 'seed', 'row', 'q_hat', 'erroneous']
KEY_FIELDS = ['n', 'q', 'w', 'channel', 'representation', 'seed']


def mean_domain_size(inst):
    """Mean |D_i| of the search tree's row domains over the active rows (needs H2)."""
    from structured_repair_search_tree import build_row_domains
    from list_based_row_domains import build_row_domains_list_based
    n, q = inst['n'], inst['q']
    L = ec.tree_budget(n, q)
    approx = inst['approx']
    H2 = inst['code']['H2']
    if approx['representation'] == 'monomial_based':
        domains = build_row_domains(inst['v'], inst['A'], approx['posterior_table'], approx['Q_hat'], H2, inst['F'], L)
    else:
        perm_post = [[approx['p_perm'][i].get(j, 0.0) for j in range(n)] for i in range(n)]
        domains = build_row_domains_list_based(inst['v'], inst['A'], perm_post, approx['p_scale'],
                                               approx['Q_hat'], H2, inst['F'], L)
    sizes = [len(domains[i]) for i in inst['A']]
    return sum(sizes) / len(sizes) if sizes else 0.0


def instance_record(inst, L_mean, t_domains):
    rec = {key: inst[key] for key in ['n', 'k', 'q', 'w', 'd_gv', 'channel', 'family', 'alpha', 'beta',
                                      'representation', 'seed']}
    rec.update({
        'rows_correct': inst['approx']['rows_correct'],
        't_active': len(inst['A']),
        'r_v': inst['truth']['r_v'],
        'mean_r_est': sum(inst['p_err'].values()),
        'K_B': ec.K_B,
        'eps': inst['truth']['eps'], 'nu': inst['truth']['nu'], 'u': inst['truth']['u'],
        'L_budget': ec.tree_budget(inst['n'], inst['q']),
        'L_domain_mean': '' if L_mean is None else L_mean,
        't_domains_s': '' if t_domains is None else t_domains,
        'sage_version': ec.sage_version(),
    })
    for d in ec.DELTAS:
        rec[f'rmax_d{d}'] = inst['rmax'][d]
    rec.update(inst['times'])
    return rec


def run(preset, shard, tree_max_n, dry_run=False):
    cfg = PRESETS[preset]
    suffix = '' if shard == (0, 1) else f'_shard{shard[0]}of{shard[1]}'
    inst_csv = os.path.join(RESULTS_DIR, f'{preset}_instances{suffix}.csv')
    rows_csv = os.path.join(RESULTS_DIR, f'{preset}_rows{suffix}.csv')

    # One work item = (n, channel, representation, seed); the weights loop is inside,
    # so that the approximation is computed once and reused for every w.
    items = [(n, ch, rep, seed) for n in cfg['ns'] for ch in cfg['channels']
             for rep in ec.REPRESENTATIONS for seed in cfg['seeds']]
    items = ec.select_shard(items, shard)
    q = cfg['q']
    n_weights = len(cfg['weights']) if cfg['weights'] else 1
    print(f"[instance_statistics] preset={preset} shard={shard} items={len(items)} "
          f"x {n_weights} weight(s) -> {inst_csv}")
    if dry_run:
        for it in items[:10]:
            print('  ', it)
        return

    done = ec.completed_keys_any(os.path.join(RESULTS_DIR, f'{preset}_instances*.csv'), KEY_FIELDS)
    inst_out = ec.CsvAppender(inst_csv, INSTANCE_FIELDS)
    rows_out = ec.CsvAppender(rows_csv, ROW_FIELDS)
    t_start = time.time()
    try:
        for idx, (n, ch_label, rep, seed) in enumerate(items, start=1):
            channel = ec.CHANNELS_BY_LABEL[ch_label]
            k = n // ec.RATE_DENOMINATOR
            weights = cfg['weights'] or [ec.default_weight(n, k, q)]
            todo = [w for w in weights if (str(n), str(q), str(w), ch_label, rep, str(seed)) not in done]
            if not todo:
                continue
            build_code = cfg['weights'] is None   # the weight sweep never needs G
            permutation, values, Q = ec.make_secret(n, q, seed)
            approx = ec.make_approximation(n, q, channel[2], channel[3], rep, seed, permutation, values, Q)
            for w in todo:
                inst = ec.assemble_instance(n, k, q, w, channel, rep, seed, permutation, values, Q, approx,
                                            build_code=build_code)
                L_mean = t_dom = None
                if build_code and n <= tree_max_n:
                    t0 = time.time()
                    L_mean = mean_domain_size(inst)
                    t_dom = time.time() - t0
                inst_out.write(instance_record(inst, L_mean, t_dom))
                for i in inst['A']:
                    rows_out.write({'n': n, 'q': q, 'w': w, 'channel': ch_label, 'representation': rep,
                                    'seed': seed, 'row': i, 'q_hat': inst['p_err'][i],
                                    'erroneous': int(i in inst['truth']['erroneous'])})
            print(f"  [{idx}/{len(items)}] n={n} {ch_label} {rep} seed={seed} "
                  f"({len(todo)} w) elapsed={time.time() - t_start:.0f}s", flush=True)
    finally:
        inst_out.close()
        rows_out.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', choices=sorted(PRESETS), required=True)
    ap.add_argument('--shard', default=None, help="i/N: run only every N-th work item, starting at i")
    ap.add_argument('--tree-max-n', type=int, default=64,
                    help="measure the tree's mean domain size only for n <= this (default 64)")
    ap.add_argument('--dry-run', action='store_true', help="print the grid and exit")
    args = ap.parse_args()
    run(args.preset, ec.parse_shard(args.shard), args.tree_max_n, args.dry_run)
