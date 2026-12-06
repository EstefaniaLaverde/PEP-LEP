"""
visualize_erasure_results.py  (strategies/09_erasure_linear_algebra_attack/)

Plots and summarizes the CSVs written by erasure_linear_algebra_attack.py.

Outputs (in plots/):
    - success_vs_erasure_q<q>.png : success rate of the linear algebra attack against
      the fraction u/n of erased rows, one panel per (k/n, n), one line per scenario, with the
      predicted LEP threshold eps* = min(k, n-k)/n as a dashed vertical line.
    - kernel_dim_measured_vs_predicted.png : measured kernel dimension of the
      LEP_joint_E1 system against the prediction u^2 - min(k,u) min(n-k,u).
    - threshold_summary.csv : for each (scenario, q, n, k) the largest fraction u/n of
      erased rows at which the attack still succeeds in at least 90% of the trials,
      next to the predicted LEP value min(k, n-k)/n.
    - zoom_table.csv : from results/zoom_*.csv (runs with --zoom), success rate and median
      kernel dimension at u = u*-1, ..., u*+4, next to the closed-form predictions.

Plain Python (pandas + matplotlib), no Sage needed. Run with:
    python visualize_erasure_results.py                 # every results/sweep_*.csv
    python visualize_erasure_results.py results/a.csv   # specific CSVs
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Fixed categorical order (never cycled), plus a distinct marker per scenario so the
# identity is not carried by color alone.
STYLE = {
    "LEP_joint_E1":      ("#2a78d6", "o", "LEP joint, (E1)"),
    "LEP_joint_E1_sums": ("#eb6834", "s", "LEP joint, (E1) + sums"),
    "LEP_indep_E1_sums": ("#1baf7a", "^", "LEP independent, (E1) + sums"),
    "PEP_E1":            ("#eda100", "D", "PEP, (E1)"),
    "PEP_E1E2_sums":     ("#e87ba4", "v", "PEP, (E1)+(E2) + sums"),
}
SUCCESS_LEVEL = 0.9


def load(paths):
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    for c in ("success", "unique", "enumerated", "is_monomial", "use_E2", "use_sums"):
        df[c] = df[c].astype(str).str.lower() == "true"
    df["k_ratio"] = (df["k"] / df["n"]).round(2)
    return df


def threshold_table(df):
    """
    Thresholds are reported as u/n (the fraction of rows actually erased), because the
    erasure_rate grid is rounded to an integer number u = round(eps * n) of rows.
    """
    rows = []
    agg = df.groupby(["scenario", "q", "n", "k", "u"])["success"].mean().reset_index()
    for (sc, q, n, k), g in agg.groupby(["scenario", "q", "n", "k"]):
        g = g.sort_values("u")
        ok = g[g["success"] >= SUCCESS_LEVEL]["u"]
        u_star = min(k, n - k)
        at = g[g["u"] == u_star]["success"]
        rows.append({"scenario": sc, "q": q, "n": n, "k": k,
                     "predicted_u_over_n": round(u_star / n, 3),
                     "empirical_u_over_n_90": round(ok.max() / n, 3) if len(ok) else 0.0,
                     "success_at_predicted_u": round(float(at.iloc[0]), 2) if len(at) else None,
                     "success_at_predicted_u_plus_1": round(float(
                         g[g["u"] == u_star + 1]["success"].iloc[0]), 2)
                     if (g["u"] == u_star + 1).any() else None})
    return pd.DataFrame(rows).sort_values(["q", "scenario", "k", "n"])


def plot_success(df, q, outdir):
    d = df[df["q"] == q]
    k_ratios = sorted(d["k_ratio"].unique())
    ns = sorted(d["n"].unique())
    fig, axes = plt.subplots(len(k_ratios), len(ns), figsize=(3.0 * len(ns), 2.8 * len(k_ratios)),
                             sharex=True, sharey=True, squeeze=False)
    for r, kr in enumerate(k_ratios):
        for c, n in enumerate(ns):
            ax = axes[r][c]
            sub = d[(d["k_ratio"] == kr) & (d["n"] == n)]
            if sub.empty:
                ax.set_visible(False)
                continue
            k = int(sub["k"].iloc[0])
            for sc, (col, mk, lab) in STYLE.items():
                s = sub[sub["scenario"] == sc]
                if s.empty:
                    continue
                m = s.groupby("u")["success"].mean()
                ax.plot(m.index / n, m.values, color=col, marker=mk, markersize=4,
                        linewidth=1.6, label=lab)
            ax.axvline(min(k, n - k) / n, color="#777777", linestyle="--", linewidth=1)
            ax.set_title("n=%d, k=%d" % (n, k), fontsize=9)
            ax.grid(True, color="#e6e6e6", linewidth=0.6)
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == len(k_ratios) - 1:
                ax.set_xlabel("erased rows u/n", fontsize=8)
            if c == 0:
                ax.set_ylabel("success rate", fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Linear algebra attack under erasures, q=%d (dashed: min(k, n-k)/n)" % q,
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    path = os.path.join(outdir, "success_vs_erasure_q%d.png" % q)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_kernel(df, outdir):
    s = df[df["scenario"] == "LEP_joint_E1"]
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    for q, col, mk in ((127, "#2a78d6", "o"), (7, "#eb6834", "s")):
        t = s[s["q"] == q]
        if t.empty:
            continue
        ax.scatter(t["predicted_kernel_dim"], t["kernel_dim"], s=14, color=col, marker=mk,
                   alpha=0.6, label="q=%d" % q)
    lim = max(s["predicted_kernel_dim"].max(), s["kernel_dim"].max()) * 1.05 + 1
    ax.plot([0, lim], [0, lim], color="#777777", linestyle="--", linewidth=1)
    ax.set_xscale("symlog"); ax.set_yscale("symlog")
    ax.set_xlabel("predicted  u^2 - min(k,u) min(n-k,u)")
    ax.set_ylabel("measured kernel dimension")
    ax.set_title("LEP, joint erasures, (E1) only", fontsize=10)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.legend(frameon=False)
    path = os.path.join(outdir, "kernel_dim_measured_vs_predicted.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def zoom_table(paths):
    """
    Success rate and median kernel dimension at u = u* + j around u* = min(k, n-k), from
    the --zoom runs, next to the two closed forms observed for random codes:
        LEP / PEP with (E1):   u^2 - min(k,u) min(n-k,u)
        PEP with (E1)+(E2):    max(0, u-k)^2 + max(0, u-(n-k))^2
    """
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["success"] = df["success"].astype(str).str.lower() == "true"
    df["j"] = df["u"] - (df[["k"]].assign(nk=df["n"] - df["k"]).min(axis=1))
    t = (df.groupby(["n", "k", "scenario", "j", "u"])
           .agg(success_rate=("success", "mean"), median_kernel_dim=("kernel_dim", "median"))
           .reset_index())
    t["pred_E1"] = t["u"] ** 2 - t[["k", "u"]].min(axis=1) * (
        pd.concat([t["n"] - t["k"], t["u"]], axis=1).min(axis=1))
    t["pred_PEP_E1E2"] = ((t["u"] - t["k"]).clip(lower=0) ** 2
                          + (t["u"] - (t["n"] - t["k"])).clip(lower=0) ** 2)
    return t


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(_THIS_DIR, "results", "sweep_*.csv")))
    df = load(paths)
    outdir = os.path.join(_THIS_DIR, "plots")
    os.makedirs(outdir, exist_ok=True)
    for q in sorted(df["q"].unique()):
        print("wrote", plot_success(df, q, outdir))
    print("wrote", plot_kernel(df, outdir))
    tt = threshold_table(df)
    tt.to_csv(os.path.join(outdir, "threshold_summary.csv"), index=False)
    print(tt.to_string(index=False))
    mism = df[(df["scenario"] == "LEP_joint_E1") & (df["kernel_dim"] != df["predicted_kernel_dim"])]
    print("\nLEP_joint_E1 runs where measured kernel dim != predicted: %d of %d"
          % (len(mism), (df["scenario"] == "LEP_joint_E1").sum()))
    bad = df[df["unique"] & ~df["success"]]
    print("Runs with a unique solution that is NOT the secret: %d" % len(bad))

    zoom_paths = sorted(glob.glob(os.path.join(_THIS_DIR, "results", "zoom_*.csv")))
    if zoom_paths:
        zt = zoom_table(zoom_paths)
        zt.to_csv(os.path.join(outdir, "zoom_table.csv"), index=False)
        print("\nZoom around u* (success rate / median kernel dim):")
        print(zt.to_string(index=False))


if __name__ == "__main__":
    main()
