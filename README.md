# PEP-LEP

Thesis repository on the **Permutation and Linear Code Equivalence Problems (PEP / LEP)**
with side-channel leakage. LEP is the hardness assumption behind code-based signatures
such as LESS.

We study how much a *noisy leak* of the secret monomial `Q` (the map that sends one code to
the other) helps an attacker. The leak is modelled by the Bitwise Bayesian Leakage Model
(BBLM), where each bit flips `0 -> 1` with probability `alpha` and `1 -> 0` with probability
`beta`. The approach is **prediction and repair**:

1. Compute a posterior on `Q` from the leak, and approximate it by a monomial `Q_hat`
   (Algorithm 6 for the matrix representation, Algorithm 5 for the two-vector one).
2. Use `Q_hat` to predict the image `vQ` of a low-weight codeword `v`.
3. Repair the prediction with a posterior-guided syndrome decoder: guided Prange or a
   best-first search tree, with a repair budget `r_max` predicted from the posterior.

We compare the cost with generic ISD at the LESS-I parameters `(n, k, q) = (252, 126, 127)`.

## Repository layout

```text
PEP-LEP/
  code/                 all the code: shared library, Chapter 5 experiments, explored strategies
    core/                 shared library (instances, posteriors, Q_hat, repair algorithms)
    experiments/          Chapter 5 of the thesis, one folder per section
    strategies/           01-09: every approach explored, in chronological order
    tests/                unit tests and LESS-scale comparisons
    archive/              superseded code and early results
  paper_summaries/      reading notes and derivations
  1059/                 vendored external library LinCodeWeightInv (ACM TOMS Algorithm 1059)
  Articulo_Tesis1.pdf   article draft
```

## Where to start

| If you want to... | Read |
|---|---|
| Get a map of all the code | [code/README.md](code/README.md) |
| Reproduce the thesis results (Chapter 5) | [code/experiments/README.md](code/experiments/README.md) |
| Understand the algorithms | the module docstrings in [code/core/](code/core/) |
| See the erasure-channel attack (not in Chapter 5) | [code/strategies/09_erasure_linear_algebra_attack/erasure_setting_summary.md](code/strategies/09_erasure_linear_algebra_attack/erasure_setting_summary.md) |
| Background on code equivalence | [paper_summaries/CodeEquivalenceSurvey.md](paper_summaries/CodeEquivalenceSurvey.md) |
| The derivation of `r_max` | [paper_summaries/rmax_ideas.md](paper_summaries/rmax_ideas.md) (also as PDF) |

## Requirements

- **SageMath** (any recent version), or the pip distribution `passagemath-standard`
  (Python 3.10 to 3.13). Run scripts with `sage -python`, and notebooks with the SageMath
  kernel.
- `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn` for the analysis and plotting scripts.
  Most of these run with plain `python3`.
- Optional: [CryptographicEstimators](https://github.com/Crypto-TII/CryptographicEstimators)
  (Section 5.8), and a C++ toolchain for `1059/` (only for the weight-spectrum notebook).

```bash
python3.12 -m venv ~/sagevenv
~/sagevenv/bin/pip install passagemath-standard numpy scipy pandas matplotlib seaborn
cd code/experiments
SAGE_PY=~/sagevenv/bin/python ./run_all.sh smoke   # quick check that everything runs
```

## Conventions

- `alpha = Pr[0 -> 1]`, `beta = Pr[1 -> 0]`. The code switched to this convention on
  2026-10-12; data produced earlier (most of `code/strategies/*/runs/`) uses the opposite one.
- `k = n/2`, `q = 127`, target weight `w = round(1.1 d_GV)` unless stated otherwise.

## License

MIT, see [LICENSE](LICENSE). The `1059/` folder is third-party code under its own terms (see
[1059/README.md](1059/README.md)).
