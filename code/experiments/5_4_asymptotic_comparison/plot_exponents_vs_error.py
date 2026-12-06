"""
plot_exponents_vs_error.py  (code/experiments/5_4_asymptotic_comparison/)

Asymptotic comparison of the repair with generic information set decoding,
as a function of the error fraction rho = eps / n (rate R = 1/2, q = 127):

  Prange        H2(rho) - (1-R) H2(rho/(1-R))     (= naive repair, Section 5.4)
  Lee-Brickell  same exponent as Prange (its gain for a constant p is polynomial)
  Stern         min over p = pi n, l = lambda n of
                  -[ 2 kappa H2(pi/kappa) + (1-R-lambda) H2((rho-2pi)/(1-R-lambda)) - H2(rho) ]
                  + max( kappa H2(pi/kappa) + pi log2(q-1),
                         2 kappa H2(pi/kappa) + 2 pi log2(q-1) - lambda log2 q ),   kappa = R/2
                (success probability of an iteration and size of the lists / collisions;
                 at pi = lambda = 0 it reduces to Prange)
  guided        (1-b) H2(R/(1-b)) - (1-b-mu) H2(R/(1-b-mu)) at the fractions (rho, b, mu)
                measured at n = 252 for every leakage instance and representation
                (figures/cost_fractions.csv, written by cost_model.py)

The generic curves are drawn up to the relative Gilbert-Varshamov distance,
where the instance has a unique solution.

Output: figures/exponents_vs_error.{pdf,png}, figures/exponents_vs_error.csv
Usage: python3 plot_exponents_vs_error.py   (after cost_model.py)
"""
import math
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cost_formulas as cf  # noqa: E402
from plot_style import REP_COLORS, REP_LABELS, FAMILY_LABELS, save  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')
Q = 127
R = 0.5
N_POINTS = 252
FAMILY_MARKERS = {'symmetric': 'o', 'asymmetric': 's', 'z_alpha0': '^', 'z_beta0': 'v'}


def h2(x):
    return cf.h2(x)


def exp_prange(rho):
    return h2(rho) - (1 - R) * h2(rho / (1 - R))


def exp_stern(rho, grid=120):
    kappa = R / 2
    best = exp_prange(rho)
    lq, lq1 = math.log2(Q), math.log2(Q - 1)
    for pi in np.linspace(0, min(kappa, rho / 2), grid):
        hk = kappa * h2(pi / kappa) if pi > 0 else 0.0
        for lam in np.linspace(0, 1 - R - (rho - 2 * pi), grid):
            rem = 1 - R - lam
            if rem <= 0 or rho - 2 * pi > rem:
                continue
            logP = 2 * hk + rem * h2((rho - 2 * pi) / rem) - h2(rho)
            work = max(hk + pi * lq1, 2 * hk + 2 * pi * lq1 - lam * lq)
            best = min(best, -logP + work)
    return best


def relative_gv(q, R, tol=1e-9):
    """omega_GV: smallest omega with H2(omega) + omega log2(q-1) = (1-R) log2 q."""
    lo, hi = 1e-9, 1 - 1 / q
    target = (1 - R) * math.log2(q)
    for _ in range(200):
        mid = (lo + hi) / 2
        if h2(mid) + mid * math.log2(q - 1) < target:
            lo = mid
        else:
            hi = mid
    return lo


def main():
    frac = pd.read_csv(os.path.join(FIG, 'cost_fractions.csv'))
    frac = frac[frac.n == N_POINTS].copy()
    frac['exp_guided'] = [cf.exponent_guided(R, b, m) for b, m in zip(frac['b'], frac['mu'])]
    frac['exp_naive'] = [cf.exponent_naive(R, r) for r in frac['rho']]
    w_gv = relative_gv(Q, R)
    print(f"relative GV distance at R = {R}, q = {Q}: {w_gv:.4f}")

    rhos = np.linspace(0.002, w_gv, 90)
    pr = [exp_prange(r) for r in rhos]
    st = [exp_stern(r) for r in rhos]
    pd.DataFrame({'rho': rhos, 'prange': pr, 'stern': st}).to_csv(os.path.join(FIG, 'exponents_vs_error.csv'),
                                                                  index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, rep in zip(axes, ['monomial_based', 'list_based']):
        ax.plot(rhos, pr, '-', color='#9e9e9e', linewidth=1.8, label='Prange = naive repair')
        ax.plot(rhos, pr, '--', color='#7f7f7f', linewidth=1.2, label='Lee-Brickell (same exponent)')
        ax.plot(rhos, st, '-.', color='#3d3d3d', linewidth=1.6, label='Stern')
        sub = frac[frac.representation == rep]
        n_undef = 0
        for fam, g in sub.groupby('family'):
            ok = g[np.isfinite(g['exp_guided'])]
            n_undef += len(g) - len(ok)
            ax.scatter(ok['rho'], ok['exp_guided'], marker=FAMILY_MARKERS[fam], s=26, color=REP_COLORS[rep],
                       edgecolors='white', linewidths=0.4, label=f'guided, {FAMILY_LABELS[fam]}')
        ax.set_xlim(0, w_gv * 1.02)
        ax.set_ylim(bottom=-0.005)
        ax.set_xlabel(r'error fraction $\rho=\varepsilon/n$')
        title = f'{REP_LABELS[rep]} representation'
        if n_undef:
            title += f' ({n_undef} instances with $b>1-R$ not shown)'
        ax.set_title(title, fontsize=9)
        print(f"{rep}: {len(sub)} leakage instances, guided exponent undefined/infinite for {n_undef}")
    axes[0].set_ylabel('exponent per coordinate')
    axes[0].legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    save(fig, FIG, 'exponents_vs_error')
    # a few numbers for the text
    for r in [0.05, 0.1, 0.2, 0.3]:
        print(f"rho={r}: Prange {exp_prange(r):.4f}  Stern {exp_stern(r):.4f}")


if __name__ == '__main__':
    main()
