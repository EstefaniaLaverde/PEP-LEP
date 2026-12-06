# Erasure setting: summary of the model and of the linear algebra attack

This folder studies the third leakage scenario of the thesis, the **erasure setting**, and the attack that solves it, which is linear algebra rather than prediction and repair.

## 1. Leakage model

The secret monomial $Q$ is stored as two lists, as in strategy 07: a permutation list $\pi$ and a list of nonzero values $v$, with $Q_{i,\pi(i)} = v_i$. In the erasure channel every list entry is either **observed exactly** or **erased**. An erased entry carries no information, and the adversary knows which entries were erased. There is no bit noise.

Erasures are applied to a **fixed number** $u = \mathrm{round}(\varepsilon n)$ of entries, where $\varepsilon$ is the erasure rate. Two modes are implemented:

| mode | what is erased |
|---|---|
| `joint` | the same $u$ rows in both lists, so whole rows of $Q$ are unknown |
| `independent` | $u$ entries of each list, chosen independently for the two lists |

For PEP the values are all equal to 1 and are public, so only the permutation list is erased and both modes coincide.

**Posterior table.** An observed entry has a point-mass posterior: probability 1 on the observed value and 0 elsewhere. An erased permutation entry is uniform over the columns not used by observed rows. An erased value is uniform over $\mathbb F_q^*$. `erasure_list_posteriors` builds these tables.

**Why prediction and repair does not help.** The framework gains its advantage by ranking candidates by likelihood. Under erasures every completion of the erased part has the same probability, so best-first enumeration degenerates into exhaustive search. Erasures instead tell the adversary *where* the uncertainty is, and this makes the problem linear.

## 2. The linear relations

Let $G_2 = S G_1 Q$ and let $H_1, H_2$ be parity-check matrices of $G_1, G_2$. With column-major $\mathrm{vec}$:

| relation | Kronecker form | valid for |
|---|---|---|
| (E1) $G_1 Q H_2^\top = 0$ | $(H_2 \otimes G_1)\,\mathrm{vec}(Q) = 0$ | LEP and PEP |
| (E2) $H_1 Q G_2^\top = 0$ | $(G_2 \otimes H_1)\,\mathrm{vec}(Q) = 0$ | PEP only, since it needs $QQ^\top = I$ |

`sanity_check_relations` confirms numerically that (E2) fails for a general monomial.

> **Note on existing code.** `transform_problem_to_syndrome_decoding` in `core/` stacks both blocks. That is correct for PEP, which is where it is currently used (strategy 02). It would be incorrect for an LEP instance, where only the (E1) block holds.

**Structure equations.** These are linear consequences of $Q$ being monomial and can be added to the system:

* **PEP:** every row and every column of the unknown block sums to 1.
* **LEP:** an erased row whose value $v_i$ was observed sums to $v_i$.

## 3. Algorithm

**Input:** $G_1$, $G_2$, $q$, the leaked lists (with `None` marking erased entries), and an enumeration budget $B$.

1. **Unknown positions.** Let $U$ be the set of rows whose permutation entry is erased, with $|U| = u$. Let $V$ be the set of columns not used by observed rows; it also has $|V| = u$. The unknowns are $X_{i,j}$ for $(i,j) \in U \times V$. In addition there is one scalar unknown at $(i, \pi(i))$ for each row whose index was observed but whose value was erased.
2. **Known part.** Build $Q_0$ from the fully observed rows and move it to the right-hand side: $b = -\mathrm{vec}(G_1 Q_0 H_2^\top)$. Do the same for (E2) when it applies.
3. **Assemble the system** $A x = b$. Its main block is $H_2[:,V] \otimes G_1[:,U]$. Add the (E2) block for PEP and, optionally, the structure equations.
4. **Solve** by Gaussian elimination and compute $d = \dim \ker A$.
   * If $d = 0$, the unique solution is the secret. The algorithm accepts it after checking that it is monomial and that $\mathrm{rref}(G_1 Q) = G_2$.
   * If $0 < d$ and $q^d \le B$, the algorithm enumerates the affine space $x_0 + \ker A$. It keeps the candidates that are monomial (permutation matrices for PEP) and satisfy $\mathrm{rref}(G_1 Q) = G_2$.
   * Otherwise the attack fails. That region is left to a combined attack (see Section 6).

The cost is polynomial: one elimination on a matrix with at most $2k(n-k) + 2u$ rows and $u^2$ columns.

## 4. Theory: the threshold

For random codes, $\mathrm{rank}(A \otimes B) = \mathrm{rank}(A)\,\mathrm{rank}(B)$ gives the rank of the (E1) block, $\min(k,u)\cdot\min(n-k,u)$. Hence

$$d_{E1} = u^2 - \min(k,u)\,\min(n-k,u),$$

and **the (E1) system determines $Q$ exactly when $u \le u^* = \min(k, n-k)$.** For $k = n/2$, half of the rows can be erased; for $k = n/4$, a quarter.

* **Just above the threshold,** with $u = u^* + j$: for $k < n/2$ the kernel dimension is $d = uj$, which grows linearly in $n$. For $k = n/2$ it is $j(2k + j)$.
* **At the threshold** $u = u^*$, uniqueness requires a $u^* \times u^*$ submatrix of $G_1$ (and, when $k = n/2$, also one of $H_2$) to be invertible. For a random matrix over $\mathbb F_q$ this happens with probability $\prod_{i\ge1}(1-q^{-i})$, which is about 0.84 for $q=7$ and 0.99 for $q=127$. This explains the small-$q$ dip seen at the threshold.

## 5. Experiments

**Setup.** $n \in \{8, 16, 24, 32, 48, 64\}$, $k \in \{n/4, n/2\}$, $q \in \{7, 127\}$ ($q = 7$ only for $n \le 32$), and $\varepsilon \in \{0, 0.05, \dots, 1\}$, with 10 trials per point. A zoom run sets $u = u^*-1, \dots, u^*+4$ exactly, for $n \le 64$, $q = 127$ and 5 trials. The enumeration budget is $B = 5000$. The five scenarios of the main sweep are:

| label | secret | erasures | equations |
|---|---|---|---|
| `LEP_joint_E1` | LEP | joint | (E1) |
| `LEP_joint_E1_sums` | LEP | joint | (E1) + row sums |
| `LEP_indep_E1_sums` | LEP | independent | (E1) + row sums |
| `PEP_E1` | PEP | n/a | (E1) |
| `PEP_E1E2_sums` | PEP | n/a | (E1) + (E2) + row and column sums |

The ablation adds `PEP_E1_sums` and `PEP_E1E2`.

**Results** (files in `results/`, plots and tables in `plots/`):

1. **The predicted threshold is exact for LEP.** For every $n$ up to 64 with $q = 127$, the attack succeeds in all trials for $u \le u^*$ and in none for $u > u^*$. Of 4200 `LEP_joint_E1` runs, the measured kernel dimension equals $u^2 - \min(k,u)\min(n-k,u)$ in all but 57. Of those 57, 53 have $q = 7$; they are the rank deficiencies explained in Section 4. See `kernel_dim_measured_vs_predicted.png`.
2. **For LEP, the structure equations and independent erasures do not move the threshold.** The curves of the three LEP scenarios coincide in `success_vs_erasure_q127.png`. Row sums reduce $d$ only by a term of order $u$, which is negligible against $uj$.
3. **For PEP, (E2) changes the shape of the kernel, not the threshold rate.** With (E1)+(E2), the measured kernel dimension matches $d = \max(0,u-k)^2 + \max(0,u-(n-k))^2$ in every zoom point. That is $j^2$ for $k = n/4$ and $2j^2$ for $k = n/2$, independent of $n$. For comparison, (E1) alone gives $d = 17, 36, 57, 80$ for $n = 64$, $k = 16$, $j = 1..4$, while (E1)+(E2) gives $1, 4, 9, 16$.
   * The number of extra rows recovered beyond $u^*$ is a small constant, independent of $n$, so the threshold fraction for PEP still tends to $\min(k, n-k)/n$:

     | equations | $k = n/4$ | $k = n/2$ |
     |---|---|---|
     | (E2) alone | +1 (via enumeration of a 1-dimensional kernel) | +0 |
     | sums alone | +1 | +1 |
     | both | +2 (the last row via enumeration of a 1-dimensional kernel) | +1 |
   * The kernel left beyond the threshold is tiny ($j^2$) and its solutions must be 0/1 permutation matrices. This makes PEP slightly beyond the threshold a natural target for a small combinatorial search.
4. **Small fields.** At $u = u^*$ the success rate for $q = 7$ is about 0.8, against about 0.98 to 1 for $q = 127$. Enumeration ($q^d \le 5000$) occasionally recovers instances one or two rows past the threshold, which happens only for $q = 7$.
5. **No false positives.** No run produced a unique solution different from the secret.
6. **Cost.** For $n = 64$, a successful attack took on average 0.04 to 0.3 s per instance (at most 1.1 s), including system construction.

## 6. Takeaways and open directions

* In the classical erasure setting, LEP and PEP are solved in polynomial time as long as no more than $\min(k, n-k)$ rows are erased. This is about $n/2$ for rate one half. The prediction and repair framework is not needed below this threshold.
* Above the threshold, the affine solution space has dimension $d$, which is linear in $n$ for LEP and quadratic in $u - u^*$ (independent of $n$) for PEP. Recovering $Q$ then becomes a search for a monomial or permutation matrix inside an affine space. Possible tools include ISD on the reduced system, or the prediction and repair framework applied to the smaller instance.
* **Mixed setting** (exact entries plus noisy entries, the scenario originally proposed): the exact entries play the role of the observed rows here. They shrink the instance to the unknown block before the noisy part goes through prediction and repair. The functions in this folder already produce that reduced system.

## 7. Files and how to run

* `erasure_linear_algebra_attack.py`: erasure instance generator, posteriors, the attack, and the sweep driver. Run from this folder with `sage -python`:
  * `sage -python erasure_linear_algebra_attack.py --quick` runs a smoke test.
  * `sage -python erasure_linear_algebra_attack.py` runs the full sweep (results written to `results/sweep_<ts>.csv`).
  * `--zoom` runs exact $u$ around $u^*$ (results written to `results/zoom_<ts>.csv`).
  * `--ablation` runs the PEP ablation.
  * `--ns`, `--qs`, `--k-ratios`, `--trials` and `--seed-offset` split the work into chunks.
* `visualize_erasure_results.py` produces the plots, `threshold_summary.csv` and `zoom_table.csv`. It only needs pandas and matplotlib.
* `results/` contains the CSVs used above:
  * `sweep_q127_n8-48.csv`, `sweep_q127_n64.csv` and `sweep_q7_n8-32.csv` (main sweep);
  * `zoom_q127.csv` (zoom run);
  * `ablation_pep_q127.csv` (ablation).

**Validation note.** These results were produced with the pip distribution of the Sage library (passagemath 10.8, with FLINT and LinBox), importing `core/instances_generator_monomial_as_list.py` unchanged. They have not yet been rerun with a full `sage` install. The code uses only standard Sage calls, so it should behave identically.
