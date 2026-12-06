# Instance statistics (shared by 5.3, 5.4 and 5.5)

`run_instance_statistics.py` builds the same instances as the repair experiments (common/exp_common.py) and measures, without decoding: r(v), the posterior mean and r_max for every delta, eps, nu, u (K_B = 1), the tree list size, and the per-row q_i with the true error indicator.

Presets: `smoke`, `main` (5.3, 5.4), `small_q` (optional, q = 11), `less_weights` (5.5). Outputs: `results/<preset>_instances*.csv` and `results/<preset>_rows*.csv`.
