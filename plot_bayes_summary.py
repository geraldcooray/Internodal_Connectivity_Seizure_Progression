"""Summary tables and figure of the point-estimate / Bayesian comparison.

Reads the bayes_metrics.json files written by run_bayes_study.py and writes, in ./results/:
    bayes_summary.txt      one row per case and estimator (all scores)
    bayes_summary_N40.png  mean-field vs full-covariance posterior for N = 40: three-network
                           model with 50, 100 and 200 seizures (filled circles) and feed-forward
                           model with 50 seizures (open diamonds)
Cases that have not been run are skipped.

Usage: python3 plot_bayes_summary.py   (after run_all_bayes.sh, or any subset of its runs)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
C_MF, C_FC = "#7f7f7f", "#257de0"
ESTIMATORS = ["point estimate", "mean-field", "full covariance"]
COLUMNS = ["cover95", "median_abs_z", "cover95_diagonal", "cover95_edge", "cover95_non-edge",
           "rmse_diagonal", "rmse_edge", "rmse_non-edge", "auc_mean", "auc_z", "soz_identified", "seconds"]


def load():
    rows = []
    for path in sorted(RESULTS.glob("*/bayes_sz*/bayes_metrics.json")):
        m = json.loads(path.read_text())
        for est in ESTIMATORS:
            if est in m:
                rows.append(dict(case=path.parent.parent.name, network=m["network"], N=m["N"],
                                 n_seizures=m["n_seizures"], estimator=est, **m[est]))
    return sorted(rows, key=lambda r: (r["N"], r["network"], r["n_seizures"], ESTIMATORS.index(r["estimator"])))


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return f"{v:.3f}" if v < 100 else f"{v:.0f}"


def main():
    rows = load()
    if not rows:
        raise SystemExit("no bayes_metrics.json found under results/; run run_bayes_study.py first")
    with open(RESULTS / "bayes_summary.txt", "w") as f:
        f.write("\t".join(["case", "seizures", "estimator"] + COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join([r["case"], str(r["n_seizures"]), r["estimator"]]
                              + [fmt(r.get(k)) for k in COLUMNS]) + "\n")
    print((RESULTS / "bayes_summary.txt").read_text())

    n40 = [r for r in rows if r["N"] == 40 and r["network"] in ("threenetworks", "feedforward")
           and r["n_seizures"] <= 200]
    if not n40:
        return
    panels = [("cover95", "95% coverage (all free entries)", 0.95),
              ("median_abs_z", "median |z|  (0.674 if calibrated)", 0.674),
              ("cover95_edge", "95% coverage, true edges", 0.95),
              ("rmse_edge", "RMSE of posterior mean, true edges", None),
              ("auc_mean", "edge AUC from ||mu_ij||", None)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.8))
    for ax, (k, title, ref) in zip(axes, panels):
        for est, col in [("mean-field", C_MF), ("full covariance", C_FC)]:
            tn = [r for r in n40 if r["network"] == "threenetworks" and r["estimator"] == est]
            ff = [r for r in n40 if r["network"] == "feedforward" and r["estimator"] == est]
            ax.plot([r["n_seizures"] for r in tn], [r[k] for r in tn], "-o", color=col, lw=2, ms=8,
                    label=f"{est}, three-network")
            ax.plot([r["n_seizures"] for r in ff], [r[k] for r in ff], "D", color=col, ms=9, mfc="white",
                    mew=2, label=f"{est}, feed-forward")
        if ref is not None:
            ax.axhline(ref, color="k", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200])
        ax.set_xticklabels(["50", "100", "200"])
        ax.minorticks_off()
        ax.set_xlabel("number of seizures")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("N = 40: mean-field vs full-covariance posterior (prior mean 0)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "bayes_summary_N40.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figure written to {RESULTS / 'bayes_summary_N40.png'}")


if __name__ == "__main__":
    main()
