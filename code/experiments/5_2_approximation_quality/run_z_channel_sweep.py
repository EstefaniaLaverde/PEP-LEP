"""
run_z_channel_sweep.py  (code/experiments/5_2_approximation_quality/)

Section 5.2.3: quality of the monomial approximation under Z-channels.
Same procedure, grid and metrics as the asymmetric/symmetric experiment of
strategies/07_list_based_prediction_and_repair/representation_noise_comparison.ipynb
(run_one_instance below is copied from that notebook, unchanged, so the
new rows are directly comparable with results/representation_noise_comparison.csv):
the same secret is leaked through both representations, with the seed
fixed by set_random_seed(seed), for n in {16, 32, 64, 124, 256},
q in {5, 11, 31, 127} and seeds 1..5.

Channels (alpha = Pr[0 -> 1], beta = Pr[1 -> 0]):
  z_alpha0: alpha = 0,  beta  in BETAS  = {0.01, 0.05, 0.1, 0.15, 0.2}        (only 1 -> 0 flips)
  z_beta0:  beta  = 0,  alpha in ALPHAS = {0.001, 0.005, 0.01, 0.015, 0.02}  (only 0 -> 1 flips)
i.e. the two edges of the asymmetric grid of Section 5.2 (alpha always the small probability).

Output: results/z_channel_comparison.csv with the columns of the notebook's
CSV plus 'channel' (z_alpha0 or z_beta0).

Usage (SageMath's Python):
    sage -python run_z_channel_sweep.py --smoke      # 8 instances at n = 16, both Z directions, every q
    sage -python run_z_channel_sweep.py [--shard 0/4]
Resumes automatically.
"""
import argparse
import math
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import exp_common as ec  # noqa: E402,F401  (sys.path bootstrap for core/)
from sage.all import GF, set_random_seed  # noqa: E402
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
)

N_VALUES = [16, 32, 64, 124, 256]
Q_VALUES = [5, 11, 31, 127]
BETAS = [0.01, 0.05, 0.1, 0.15, 0.2]       # Pr[1 -> 0], same grid as the asymmetric experiment
ALPHAS = [0.001, 0.005, 0.01, 0.015, 0.02]  # Pr[0 -> 1], always the small one
SEEDS = list(range(1, 6))
CHANNELS = [('z_alpha0', 0.0, b) for b in BETAS] + [('z_beta0', a, 0.0) for a in ALPHAS]

RESULTS_CSV = os.path.join(_THIS_DIR, 'results', 'z_channel_comparison.csv')
FIELDNAMES = [
    'n', 'q', 'channel', 'alpha', 'beta', 'seed', 'representation',
    'row_accuracy', 'perm_accuracy', 'value_accuracy',
    'raw_matrix_entry_corruption_rate', 'raw_perm_corruption_rate', 'raw_value_corruption_rate',
    'elapsed_s',
]
KEY_FIELDS = ['n', 'q', 'alpha', 'beta', 'seed', 'representation']


def run_one_instance(n, q, alpha, beta, seed):
    """Copied from representation_noise_comparison.ipynb (cell 7), unchanged in logic."""
    set_random_seed(seed)
    F = GF(q)
    permutation, values = generate_random_monomial_as_lists(n, q, is_permutation=False)
    Q = monomial_lists_to_matrix(n, q, permutation, values)
    results = []

    t0 = time.time()
    Q_noisy = generate_bit_channel_hint(Q, q, alpha, beta)
    n_wrong_entries = sum(1 for i in range(n) for j in range(n) if int(Q_noisy[i][j]) != int(Q[i, j]))
    posterior_table = compute_posterior_table_exact(Q_noisy, n, q, alpha, beta, is_permutation=False)
    Q_hat, S, D_loc, pi = monomial_approximation(posterior_table, F)
    rows_full = sum(1 for i in range(n) if list(Q_hat[i]) == list(Q[i]))
    elapsed_mono = time.time() - t0
    results.append({
        'n': n, 'q': q, 'alpha': alpha, 'beta': beta, 'seed': seed, 'representation': 'monomial_based',
        'row_accuracy': float(rows_full / n), 'perm_accuracy': float('nan'), 'value_accuracy': float('nan'),
        'raw_matrix_entry_corruption_rate': float(n_wrong_entries / (n * n)),
        'raw_perm_corruption_rate': float('nan'), 'raw_value_corruption_rate': float('nan'),
        'elapsed_s': elapsed_mono,
    })

    t0 = time.time()
    perm_bit_width = math.ceil(math.log2(n))
    value_bit_width = math.ceil(math.log2(q))
    noisy_permutation = generate_bit_channel_hint_for_list(permutation, alpha, beta, bit_width=perm_bit_width)
    noisy_values = generate_bit_channel_hint_for_list(values, alpha, beta, bit_width=value_bit_width)
    n_wrong_perm = sum(1 for i in range(n) if int(noisy_permutation[i]) != permutation[i])
    n_wrong_value = sum(1 for i in range(n) if int(noisy_values[i]) != int(values[i]))
    p_perm, p_scale = compute_vector_posteriors_list_based(noisy_permutation, noisy_values, n, q, alpha, beta,
                                                           is_permutation=False)
    Q_hat_v, S_perm, d_hat, pi_hat = monomial_approximation_vector(p_perm, p_scale, F)
    n_perm_correct = sum(1 for i in range(n) if pi_hat[i] == permutation[i])
    n_value_correct = sum(1 for i in range(n) if d_hat[i] == values[i])
    n_row_correct = sum(1 for i in range(n) if pi_hat[i] == permutation[i] and d_hat[i] == values[i])
    elapsed_list = time.time() - t0
    results.append({
        'n': n, 'q': q, 'alpha': alpha, 'beta': beta, 'seed': seed, 'representation': 'list_based',
        'row_accuracy': float(n_row_correct / n), 'perm_accuracy': float(n_perm_correct / n),
        'value_accuracy': float(n_value_correct / n), 'raw_matrix_entry_corruption_rate': float('nan'),
        'raw_perm_corruption_rate': float(n_wrong_perm / n), 'raw_value_corruption_rate': float(n_wrong_value / n),
        'elapsed_s': elapsed_list,
    })
    return results


def check_finite(rows):
    """The Z-channel creates exact zeros in the likelihoods; flag any NaN accuracy."""
    for r in rows:
        if r['row_accuracy'] != r['row_accuracy']:
            raise RuntimeError(f"NaN row accuracy in {r}")


def main(smoke, shard, dry_run):
    if smoke:
        combos = [(16, q, ch, a, b, 1) for q in Q_VALUES for (ch, a, b) in [CHANNELS[2], CHANNELS[7]]]
        out_csv = os.path.join(_THIS_DIR, 'results', 'z_channel_smoke.csv')
    else:
        combos = [(n, q, ch, a, b, s) for n in N_VALUES for q in Q_VALUES for (ch, a, b) in CHANNELS for s in SEEDS]
        combos = ec.select_shard(combos, shard)
        suffix = '' if shard == (0, 1) else f'_shard{shard[0]}of{shard[1]}'
        out_csv = RESULTS_CSV.replace('.csv', f'{suffix}.csv')
    print(f"[z_channel] {len(combos)} instances (x 2 representations) -> {out_csv}")
    if dry_run:
        return
    pattern = out_csv if smoke else os.path.join(_THIS_DIR, 'results', 'z_channel_comparison*.csv')
    done = ec.completed_keys_any(pattern, KEY_FIELDS)
    out = ec.CsvAppender(out_csv, FIELDNAMES)
    t_start = time.time()
    try:
        for idx, (n, q, ch, a, b, s) in enumerate(combos, start=1):
            if (str(n), str(q), str(a), str(b), str(s), 'list_based') in done:
                continue
            rows = run_one_instance(n, q, a, b, s)
            check_finite(rows)
            for r in rows:
                out.write(dict(r, channel=ch))
            if smoke or idx % 20 == 0 or idx == len(combos):
                print(f"  [{idx}/{len(combos)}] n={n} q={q} {ch} alpha={a} beta={b} seed={s} "
                      f"row_acc(matrix)={rows[0]['row_accuracy']:.2f} row_acc(two-vector)={rows[1]['row_accuracy']:.2f} "
                      f"({time.time() - t_start:.0f}s)", flush=True)
    finally:
        out.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--shard', default=None)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    main(args.smoke, ec.parse_shard(args.shard), args.dry_run)
