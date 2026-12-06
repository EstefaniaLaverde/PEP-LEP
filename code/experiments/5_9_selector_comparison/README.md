# 5.9 Comparison of the error-region selectors (no decoding)

Compares, on the same instances as `instance_statistics` and 5.6/5.7, the marginal
selector (Algorithm 15, K_B = 1, used in 5.6/5.7) with the assignment-consistent
selector (Algorithm 16, `core/assignment_error_region.py`), without running any decoder.

For every instance and selector configuration it records the region size `nu = |B|`,
the covered error coordinates `u = |B cap Supp(e*)|`, `eps`, whether the whole error is
covered (`u = eps`), whether `|B| <= n - k` (the minimum-overlap sampler can avoid B), and
log2 P_avoid for both samplers at the true (nu, u, eps).

Assignment-consistent configurations: L in {5, 20} retained assignments (one Murty search
with L = 20 reused for L = 5) and M_B in {|A| (~ B_pred), |B_marg| (same size as the
marginal region), n - k}.

    ./run_all.sh selectors     # runs the sharded measurement (preset main), then the analysis
    python3 analyze_selector_comparison.py --preset main   # figures only

Outputs: `results/main_selectors*.csv`, and in `figures/`:
`selector_coverage_vs_n`, `selector_region_size_vs_n`, `selector_coverage_n252`,
`selector_summary.{csv,tex}`.
