# code/: map of the codebase

Everything that runs lives here: the shared library (`core/`), the experiments of
Chapter 5 of the thesis (`experiments/`), every strategy explored along the way
(`strategies/`), tests (`tests/`), and superseded code (`archive/`).

```text
code/
  core/              shared library, imported by experiments/, strategies/ and tests/
  experiments/       Chapter 5 of the thesis, one folder per section (start at experiments/README.md)
  strategies/        one numbered folder per approach that was explored
    01_nqueens_backtracking/                  early backtracking approach for PEP
    02_isd_syndrome_decoding_prototypes/      standalone Prange / Lee-Brickell ISD exploration
    03_gv_bound_instance_sizing/              GV-bound / target-weight sanity checks
    04_error_distribution_analysis/           noise / error distribution analysis
    05_full_parameter_sweep/                  the large enumerator x repair-algorithm sweep
    06_planted_codeword_repair_isolation/     isolates the repair stage; first r_max experiment
    07_list_based_prediction_and_repair/      Q as two lists (permutation, values) + Algorithm 5
    08_structured_repair_search_tree/         best-first search tree for structured repair
    09_erasure_linear_algebra_attack/         erasure leakage setting, solved by linear algebra
  tests/             unit tests, validations and LESS-scale comparisons
  archive/           superseded code and early results, kept for history only
```

**Where to start:**
- To reproduce the thesis results, read [experiments/README.md](experiments/README.md).
- To understand the algorithms, read `core/` in the order listed below.
- To see how an idea evolved, read `strategies/` in numerical order.

## Requirements

Almost everything needs **SageMath** (run scripts with `sage -python script.py`, and
notebooks with the SageMath kernel). If you don't have a full Sage install, the pip
distribution works:

```bash
python3.12 -m venv ~/sagevenv
~/sagevenv/bin/pip install passagemath-standard pandas seaborn matplotlib scipy
```

The following run on plain `python3` with numpy/scipy/pandas/matplotlib:
- `core/posterior_repair_radius.py` and `core/assignment_error_region.py`;
- the analysis and plot scripts of `experiments/` (`analyze_*.py`, `plot_*.py`,
  `cost_model.py`, `less_cost_estimate.py`);
- `tests/validate_row_domains_logic.py`.

`experiments/5_8_*` optionally uses
[CryptographicEstimators](https://github.com/Crypto-TII/CryptographicEstimators).
`strategies/06_*/lincodeweightinv_analysis.ipynb` uses the external C++ library in
[`../1059/`](../1059/README.md).

## core/

The shared library that the rest of `code/` imports. Each file has a detailed module
docstring.

| File | What it contains |
|---|---|
| `instances_generator.py` | Random LEP/PEP instances: generator matrices, random monomial/permutation secrets, noisy hints (field-level channel and bit-flip channel). |
| `instances_generator_monomial_as_list.py` | Same as above, plus the **two-vector** representation of the secret (permutation list + diagonal values), leaked bitwise. |
| `LEP_prediction_and_repair_v2.py` | The prediction-and-repair framework: BBLM posterior table, monomial approximation `Q_hat` (Algorithm 6) and its vector version (Algorithm 5), and the repair algorithms `induced_sd_repair` (naive Prange), `structured_sd_repair`, and `posterior_aware_prange_repair` (guided Prange). Also includes the cost/statistics helpers used by Chapter 5. The `_v2` suffix is historical: this is the current version. |
| `structured_repair_search_tree.py` | Structured repair by constrained best-first enumeration (`CompletionBound`, `RowEnumerationIterator`, `build_row_domains`, depth-first variant). |
| `posterior_repair_radius.py` | `r_max` from the instance's own posterior (Poisson-binomial over per-row error probabilities). Sage-free. |
| `assignment_error_region.py` | Algorithm 16, the assignment-consistent error-region selector, with k-best injective assignments (Murty). Sage-free. Self-test: `python3 assignment_error_region.py`. |

**Important convention:** since 2026-10-12, `alpha = Pr[0 -> 1]` and `beta = Pr[1 -> 0]`.
Results produced before that date use the opposite convention (see the audit in
[experiments/README.md](experiments/README.md#problems-found-in-the-earlier-code-and-data-audit-of-2026-10-16)).

## experiments/

The Chapter 5 experiments, one subfolder per section (5.1 to 5.9), plus `common/` (shared
instance construction, cost formulas, plot style) and `run_all.sh` (entry point). Run scripts
write CSVs to `results/` and analysis scripts write figures and LaTeX tables to `figures/`.
See [experiments/README.md](experiments/README.md) for the layout, conventions, status and
how to run them.

## strategies/

Each folder is one approach or question that was explored. **When you start something new,
add a new numbered folder** (`10_your_strategy_name/`) with a descriptive name. Add an entry
to this README, and put a summary docstring or markdown cell at the top of each script or
notebook in the folder.

Most saved data under `strategies/*/runs/` predates the 2026-10-12 convention switch (see
above).

### 01_nqueens_backtracking/
Solves PEP by backtracking, inspired by the n-queens problem: placing a permutation matrix
is treated like placing non-attacking queens, without the diagonal constraint. Standalone,
with no dependency on `core/`.
- `nqueens_pep_solver.py`: the solver.
- `nqueens_parameter_sweep.ipynb`: parameter sweep over the solver.

### 02_isd_syndrome_decoding_prototypes/
Turns PEP/LEP into a syndrome-decoding problem and solves it with classical Information Set
Decoding (Prange, then Lee-Brickell), before this was folded into the posterior-guided
framework. Predates `core/`.
- `prange_isd_exploration.ipynb`: plain Prange ISD.
- `lee_brickell_isd_exploration.ipynb` / `lee_brickell_isd_exploration_script.py`:
  Lee-Brickell ISD, as a notebook and as an equivalent script.
- `lee_brickell_batch_experiments.py`: batch Lee-Brickell trials for a given `(n, k)`.
- `run_batch_experiment_cli.py`: CLI wrapper around the above.
- `run_batch_experiments_on_modal.py`: the same experiments, fanned out as parallel jobs on
  Modal (modal.com). **Not verified since the Aug 2026 reorganization**; see its docstring.

### 03_gv_bound_instance_sizing/
Sanity-checks the Gilbert-Varshamov bound and Hamming-ball-volume formulas, in order to pick
target weights.
- `gv_bound_sanity_checks.ipynb`

### 04_error_distribution_analysis/
Empirical distribution of the bit-flip channel's induced errors, and how well the measured
rates match the requested `alpha`/`beta`.
- `error_distribution_analysis.ipynb`: matrix representation.
- `error_distribution_analysis_rref.ipynb`: the same analysis, RREF-normalized.
- `error_distribution_analysis_list_based.ipynb`: the same analysis, two-vector representation.

### 05_full_parameter_sweep/
The first full-pipeline sweep (instance → posterior → `Q_hat` → prediction and repair) over
`(n, k, q, alpha, beta, rmax, weight_factor, budgets, enum_version, repair_algorithm)`. It uses
the old alpha/beta convention.
- `run_lep_experiments.py`: the sweep driver (checkpoints every run to CSV).
- `visualize_sweep_results.py`: plots and a summary table from a results CSV.
- `results/`: results CSVs, plus `results_guide.md` (column-by-column schema reference).
- `plots_large_tests/`, `plots_small_tests_v1/`, `plots_small_tests_v2/`: plots of the large
  and small sweeps (`v1`/`v2` give the generation order; see `results/` for the source CSVs).

### 06_planted_codeword_repair_isolation/
Isolates the repair stage from the low-weight-codeword *search* by planting a codeword of the
target weight in the generator matrix. That search is a hard problem in its own right near
the GV bound.
- `planted_codeword_repair_test.py`: the planted-codeword construction and repair test; saves
  every run to `runs/` (`.sobj` + `.json`) when `SAVE_RUN = True`.
- `search_low_weight_codeword_sage_isd.py`: attempt at using Sage's
  `LinearCodeInformationSetDecoder` as the enumerator, which falls back to Lee-Brickell from
  `core/` (see its docstring for why).
- `visualize_runs.ipynb`: aggregate view of `runs/*.json`, plus a deep dive into one run via
  `runs/*.sobj`.
- `run_rmax_posterior_experiment.py` + `rmax_posterior_results_analysis.ipynb`: the first
  `r_max` coverage experiment (`csv_results/`, `image_results/`). **Superseded** by
  `experiments/instance_statistics` + `experiments/5_3_rmax_prediction` (old convention,
  matrix representation only).
- `lincodeweightinv_analysis.ipynb`: runs a saved run's `G1` through LinCodeWeightInv
  ([`../1059/`](../1059/README.md)) via the bridge `1059/Src/testProgram/LinCodeBridge.cpp`.
  The notebook computes either the full weight spectrum or counts codewords below
  `target_weight`.

### 07_list_based_prediction_and_repair/
Represents the secret monomial `Q` as two lists (permutation, diagonal values) instead of an
n x n matrix, and reconstructs it with Algorithm 5 (`monomial_approximation_vector`).
- `list_based_posterior_pseudocode.md`: design notes for the entrywise-table route.
- `list_based_row_domains.py`: fixes the incompatibility between the list-based leakage and
  the search tree, by building row domains directly from the two independent channels.
- `planted_codeword_repair_test_list_based.py`: list-based counterpart of the 06 test (entrywise
  table + Algorithm 6).
- `planted_codeword_repair_test_list_based_algo5.py`: the same test using Algorithm 5 instead.
- `algorithm5_demo.ipynb`: small interactive demo of Algorithm 5 (`Q` vs `Q_hat`, posteriors).
- `representation_noise_comparison.ipynb` / `representation_noise_comparison_symmetric.ipynb`:
  **thesis Sections 5.2.1 and 5.2.2** (approximation quality, matrix vs two-vector,
  asymmetric and symmetric channels). Data: `runs/representation_noise_comparison*.csv`;
  figures: `runs/figures*/`.

### 08_structured_repair_search_tree/
The best-first search tree for structured repair (`core/structured_repair_search_tree.py`),
wired into the planted-codeword pipeline.
- `structured_repair_search_tree_demo.py`: smoke test comparing three repairs on the same
  instance: brute-force `structured_sd_repair`, best-first, and depth-first.
- `planted_codeword_repair_test_search_tree.py`: planted-codeword test with the search tree,
  for the monomial-based, list-based and list-based-naive leakages; saves runs to `runs/`.
- `search_tree_results_comparison.ipynb`: compares the saved runs.

### 09_erasure_linear_algebra_attack/
Third leakage scenario: the erasure channel on the list representation of `Q`. The secret is
recovered by linear algebra. The known rows are moved to the right-hand side of
`G1 Q H2^T = 0`, and the unknown block is solved by Gaussian elimination. The attack succeeds
in polynomial time iff `u <= min(k, n-k)` rows are erased (LEP), confirmed up to n = 64. This
scenario is not part of Chapter 5.
- `erasure_setting_summary.md`: model, algorithm, theory and results (start here).
- `erasure_linear_algebra_attack.py`: instance generator, attack and sweep driver
  (`--quick`, `--zoom`, `--ablation`).
- `visualize_erasure_results.py`: plots and summary tables in `plots/`.
- `results/`: the CSVs behind the summary.

## tests/

| File | What it is |
|---|---|
| `test_structured_repair.py` | Unit tests for the row-domain construction (hand-checkable instances, n <= 6). Needs Sage. |
| `validate_row_domains_logic.py` | Pure-Python check that the new row-domain selection keeps the true hypothesis whenever the old one could miss it. |
| `less_scale_repair_algorithm_comparison.py` | Search tree vs guided vs naive Prange at LESS-I `(252, 126, 127)`. **Superseded** by `experiments/5_6_measured_repair` (it used `K_B = 143`, i.e. guided = naive). |
| `less_scale_single_instance_comparison.ipynb`, `less_scale_single_instance_prange_only.ipynb` | Single-instance walk-throughs at LESS-I (outputs in the old convention). |

`tests/_to_delete/` and `strategies/07_*/_to_delete/` hold temporary scripts and backups
(including a copy of `core/` from before the Chapter 5 changes). They are git-ignored.
Delete them once you no longer need them.

## archive/

Superseded code and results, kept only for history. Nothing outside `archive/` imports from
here.
- `lep_prediction_and_repair_v1_superseded.py`: the original prediction-and-repair
  implementation.
- `early_prototypes/`: four generations of exploratory utility modules (`prototype_utils_v1.py`
  to `v4.py`) and `find_compatible_pairs_exploration.ipynb`, from before `core/` existed.
- `old_unchanged_files/`: verbatim snapshot of the top-level files as they were before the
  Aug 2026 reorganization (cleaned-up versions now live in `strategies/` and `core/`).
- `legacy_test_results/`: result CSVs of the earliest experiments (n-queens backtracking,
  Lee-Brickell decoding, RREF backtracking), formerly the top-level `TestResults/` folder.

## A note on imports

Scripts under `strategies/*/` and `tests/` that import from `core/` add a small `sys.path`
bootstrap near the top, so the import works from any working directory. The experiments do the
same through `experiments/common/exp_common.py`. If you add a script that needs `core/`, copy
that pattern rather than writing a bare `from instances_generator import ...`.
