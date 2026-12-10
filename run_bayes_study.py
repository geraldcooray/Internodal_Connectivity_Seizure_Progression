"""Point estimate and Bayesian estimates of W on the same simulated recordings.

For one ground-truth network and one or more numbers of seizures, this script
  1. simulates the seizures (each recording starts at baseline, runs to a spontaneous
     onset and continues until every channel is back at baseline);
  2. estimates the couplings in three ways, all under the same Gaussian prior
     (mean 0, sd 1/sqrt(0.1) on the couplings W_ij and 10 on the diagonal blocks W_ii):
       - point estimate: the maximum a posteriori (ridge) estimate,
       - mean-field posterior: factorised Gaussian, started from the prior,
       - full-covariance posterior: one Gaussian per target channel, started from the prior;
  3. scores each estimate against the truth, by class of coupling (diagonal blocks, true
     edges, non-edges): coverage of the 95% credible intervals and median |z| (posteriors
     only), RMSE of the estimate, AUC for edge detection and identification of the seizure
     onset zone (SOZ);
  4. writes the figures of Appendix A of the paper for this case.

Unlike run_potts_sample_size.py, channels that never leave baseline are not removed: the
posterior keeps their couplings at the prior.

Usage, with the network set by environment variables as in run_potts_demo.py:
    POTTS_N=20 BAYES_NSZ=20,50 python3 run_bayes_study.py
    POTTS_N=40 BAYES_NSZ=50 python3 run_bayes_study.py
    POTTS_N=40 POTTS_NET=threenetworks BAYES_NSZ=50,100,200 python3 run_bayes_study.py
BAYES_NSZ: numbers of seizures (default 50). BAYES_JOBS: parallel processes (default: all
cores). BAYES_METHODS: subset of "point,meanfield,fullcov" (default all three).

Outputs, per number of seizures n, in ./results/N<channels>[_<network>]/bayes_sz<n>/:
    bayes_simulated_seizures.png  first four recordings
    fullcov_state_blocks.png      truth, posterior mean, sd and |mu|/sd of the full posterior
    meanfield_state_blocks.png    the same for the mean-field posterior
    fullcov_vs_meanfield.png      the two posteriors against the truth and each other
    fullcov_correlations.png      posterior correlations of the couplings into two channels
    bayes_metrics.json            all scores, run times and convergence
    bayes_results.npz             data, truth and all three estimates (incl. covariances)

The data are simulated from a generator seeded with 2026 + 100 N + n (+1 for multi-network
models), so the runs reproduce the data and results of Section 5 and Appendix A of the paper.
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

import bayesian_estimation as be
import run_potts_demo as demo
import seizure_propagation as pm
from seizure_propagation import ALPHA, BETA, GAMMA

T = demo.T
DATA_SEED = 2026
Z95 = 1.959964
NSZ = [int(n) for n in os.environ.get("BAYES_NSZ", "50").split(",")]
N_JOBS = int(os.environ.get("BAYES_JOBS", os.cpu_count() or 1))
METHODS = os.environ.get("BAYES_METHODS", "point,meanfield,fullcov").split(",")
C_DIAG, C_EDGE, C_NON = "#257de0", "#f47230", "#00b894"
C_MF, C_FC = "#7f7f7f", C_DIAG
SYM = ["\\sigma_b", "\\sigma_s", "\\sigma_p"]
NET_LABEL = {"feedforward": "feed-forward", "twonetworks": "two-network", "threenetworks": "three-network",
             "reciprocal": "reciprocal", "multifocal": "multifocal"}[demo.NETWORK]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def simulate(W, theta, n, seed):
    rng = np.random.default_rng(seed)
    seqs, onsets = [], []
    for _ in range(n):
        seq, k = pm.simulate_one_seizure(W, theta, T, rng=rng)
        seqs.append(seq)
        onsets.append(k)
    return seqs, onsets


def data_seed(n):
    return DATA_SEED + 100 * demo.N + n + (0 if demo.N_NETWORKS == 1 else 1)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def entry_classes(A, free):
    """Masks over (N, N, Q, Q) of the free entries: diagonal blocks, true edges, non-edges."""
    N = A.shape[0]
    eye = np.eye(N, dtype=bool)
    return {"diagonal": eye[:, :, None, None] & free,
            "edge": ((A > 0) & ~eye)[:, :, None, None] & free,
            "non-edge": ((A == 0) & ~eye)[:, :, None, None] & free}


def auc(score, A):
    off = ~np.eye(A.shape[0], dtype=bool)
    pos, neg = score[off & (A > 0)], score[off & (A == 0)]
    return ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))


def soz_found(mu, onset):
    idx = np.arange(mu.shape[0])
    return bool(set(np.argsort(-mu[idx, idx, BETA, ALPHA])[:len(onset)]) == set(onset))


def score(A, W, mu, free, onset, lam=None):
    """Scores of an estimate mu (and posterior sd lam, if a posterior)."""
    cls = entry_classes(A, free)
    out = {f"rmse_{k}": float(np.sqrt(((mu - W)[m] ** 2).mean())) for k, m in cls.items()}
    out["auc_mean"] = float(auc(np.sqrt((mu ** 2).sum(axis=(2, 3))), A))
    out["soz_identified"] = soz_found(mu, onset)
    if lam is not None:
        z = np.abs(W - mu)[free] / lam[free]
        out.update(cover95=float(np.mean(z <= Z95)), cover68=float(np.mean(z <= 1.0)),
                   median_abs_z=float(np.median(z)))
        for k, m in cls.items():
            out[f"cover95_{k}"] = float(np.mean(np.abs(W - mu)[m] <= Z95 * lam[m]))
        z2 = np.where(free, (mu / np.where(free, lam, 1.0)) ** 2, 0.0).sum(axis=(2, 3))
        out["auc_z"] = float(auc(z2, A))
    return out


def correlations(Sigma):
    return np.concatenate([(S / np.outer(np.sqrt(np.diag(S)), np.sqrt(np.diag(S))))[np.triu_indices(len(S), 1)]
                           for S in Sigma])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_rasters(seqs, onsets, N, path, n_show=4, n_pre=20):
    cmap = ListedColormap(["#e8e8e8", "#c0392b", "#2c6fbb"])
    n_show = min(n_show, len(seqs))
    fig, axes = plt.subplots(n_show, 1, figsize=(9, 1.5 * n_show), sharex=True)
    for ax, seq, k in zip(np.atleast_1d(axes), seqs, onsets):
        start = max(0, k - n_pre)
        ax.imshow(seq[start:].T, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
                  extent=(start - k - 0.5, len(seq) - k - 0.5, N - 0.5, -0.5))
        ax.axvline(-0.5, color="k", lw=0.8, ls="--")
        ax.set_ylabel("channel")
    np.atleast_1d(axes)[-1].set_xlabel("steps relative to seizure onset")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(k)) for k in range(3)]
    fig.legend(handles, ["baseline", "seizure", "postictal"], loc="upper right", ncol=3, frameon=False)
    net = NET_LABEL if NET_LABEL.endswith("network") else NET_LABEL + " network"
    fig.suptitle(f"Simulated seizures, N = {N} {net} (first {n_show})", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_blocks(A, W_true, mu, lam, path, title):
    """Rows: blocks (s, r); columns: truth, posterior mean, posterior sd, |mu| / sd."""
    pairs = [(BETA, BETA), (GAMMA, BETA), (BETA, GAMMA), (GAMMA, GAMMA)]
    N = A.shape[0]
    vmax = np.abs(np.concatenate([W_true[:, :, 1:, 1:].ravel(), mu[:, :, 1:, 1:].ravel()])).max()
    fig, axes = plt.subplots(len(pairs), 4, figsize=(12.5, 2.9 * len(pairs)))
    ys, xs = np.nonzero(A)
    for r, (s, q) in enumerate(pairs):
        lab = f"$W_{{ij}}^{{{SYM[s]}{SYM[q]}}}$"
        panels = [(W_true[:, :, s, q], f"true {lab}", dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)),
                  (mu[:, :, s, q], "posterior mean", dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)),
                  (lam[:, :, s, q], "posterior sd $\\lambda$", dict(cmap="viridis", vmin=0)),
                  (np.abs(mu[:, :, s, q]) / np.maximum(lam[:, :, s, q], 1e-12),
                   "$|\\mu| / \\lambda$", dict(cmap="viridis", vmin=0, vmax=6))]
        for c, (img, t, kw) in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(img, **kw)
            if c == 3:
                ax.scatter(xs, ys, marker="s", facecolors="none", edgecolors="w", s=900 / N, lw=0.7)
            ax.set_title(t, fontsize=9, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{lab}\ntarget i")
            if r == len(pairs) - 1:
                ax.set_xlabel("source j")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title + "  (white squares: true edges)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(A, W, mf, fc, free, path, title):
    """(a) full posterior vs truth, (b) means, (c) sds of the two posteriors, (d) calibration."""
    cls = entry_classes(A, free)
    colors = {"diagonal": C_DIAG, "edge": C_EDGE, "non-edge": C_NON}
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    lim = np.abs(np.concatenate([W[free], fc["mu"][free], mf["mu"][free]])).max() * 1.05

    ax = axes[0]
    for name, m in cls.items():
        ax.errorbar(W[m], fc["mu"][m], yerr=Z95 * fc["lam"][m], fmt="o", ms=3, lw=0.6,
                    color=colors[name], alpha=0.6, label=name)
    ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="true $W_{ij}^{sr}$",
           ylabel="full-covariance mean ($\\pm$1.96 sd)")
    ax.legend(frameon=False, fontsize=8, title="block", title_fontsize=8)
    ax.set_title("Full covariance: posterior vs truth", loc="left", fontsize=10)

    ax = axes[1]
    for name, m in cls.items():
        ax.scatter(mf["mu"][m], fc["mu"][m], s=8, color=colors[name], alpha=0.6)
    ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="mean-field mean", ylabel="full-covariance mean")
    ax.set_title("Posterior means", loc="left", fontsize=10)

    ax = axes[2]
    for name, m in cls.items():
        ax.scatter(mf["lam"][m], fc["lam"][m], s=8, color=colors[name], alpha=0.6)
    lo = min(mf["lam"][free].min(), fc["lam"][free].min()) * 0.8
    hi = max(mf["lam"][free].max(), fc["lam"][free].max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="mean-field sd $\\lambda$",
           ylabel="full-covariance marginal sd $\\sqrt{\\Sigma_{ee}}$")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    ax.set_title("Posterior sd", loc="left", fontsize=10)

    ax = axes[3]
    bins = np.linspace(-6, 6, 49)
    for res, col, name in [(mf, C_MF, "mean-field"), (fc, C_FC, "full covariance")]:
        z = ((res["mu"] - W) / np.where(free, res["lam"], 1.0))[free]
        ax.hist(np.clip(z, -6, 6), bins=bins, density=True, histtype="step", lw=1.8, color=col,
                label=f"{name}: {np.mean(np.abs(z) <= Z95):.0%} in 95% CI")
    xx = np.linspace(-6, 6, 300)
    ax.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color="k", lw=1, ls="--", label="N(0, 1)")
    ax.set(xlabel="$(\\mu - W_{true}) / sd$ (clipped at $\\pm$6)", ylabel="density")
    ax.set_ylim(0, 0.62)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Calibration, all free entries", loc="left", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlations(Sigma, free, A, targets, path, title):
    """Posterior correlation matrices of the couplings into selected target channels."""
    fig, axes = plt.subplots(1, len(targets), figsize=(6.2 * len(targets), 5.8))
    for ax, i in zip(np.atleast_1d(axes), targets):
        mask = be._row_layout(free[i])
        rows, cols = np.nonzero(mask)
        src, r = cols // 3, cols % 3
        # Order: diagonal block first, then sources with a true edge into i, then the rest.
        key = [(0 if j == i else 1 if A[i, j] else 2, j, s, rr) for j, s, rr in zip(src, rows, r)]
        order = np.array(sorted(range(len(key)), key=lambda e: key[e]))
        S = Sigma[i][np.ix_(order, order)]
        sd = np.sqrt(np.diag(S))
        C = S / np.outer(sd, sd)
        np.fill_diagonal(C, np.nan)
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        labels = [f"{'self' if src[e] == i else src[e]}: ${SYM[rows[e]]}{SYM[r[e]]}$" for e in order]
        ax.set_xticks(range(len(order)))
        ax.set_yticks(range(len(order)))
        ax.set_xticklabels(labels, rotation=90, fontsize=5)
        ax.set_yticklabels(labels, fontsize=5)
        groups = [key[e][0] for e in order]
        for b in np.flatnonzero(np.diff(groups)):
            ax.axhline(b + 0.5, color="k", lw=0.8)
            ax.axvline(b + 0.5, color="k", lw=0.8)
        inputs = ", ".join(map(str, np.flatnonzero(A[i])))
        ax.set_title(f"target {i} (true inputs: {inputs or 'none'})", loc="left", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, label="posterior correlation")
    fig.suptitle(title + "  [blocks: self | true inputs | other sources; labels source:$W^{sr}$]",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------

def run_case(A, W, theta, n):
    N, onset = demo.N, demo.ONSET
    out = demo.OUT_DIR / f"bayes_sz{n}"
    out.mkdir(parents=True, exist_ok=True)
    seqs, onsets = simulate(W, theta, n, data_seed(n))
    first = [np.flatnonzero(s[k] == BETA) for s, k in zip(seqs, onsets)]
    _, counts, _ = pm.transition_statistics(seqs)
    case = f"N = {N} {NET_LABEL}, {n} seizures"
    print(f"\n== {case}: {int(counts.sum())} transitions, {len(counts)} configurations", flush=True)
    plot_rasters(seqs, onsets, N, out / "bayes_simulated_seizures.png")

    free, _ = pm.free_mask(N)
    metrics = {"network": demo.NETWORK, "N": N, "n_seizures": n, "seed": data_seed(n),
               "transitions": int(counts.sum()), "configurations": int(len(counts)),
               "edges": int(A.sum()), "soz": onset}
    counts_first = np.bincount(np.concatenate(first), minlength=N)
    metrics["soz_identified_first_onset"] = bool(set(np.argsort(-counts_first, kind="stable")[:len(onset)])
                                                 == set(onset))
    saved = dict(A=A, W_true=W, onset=np.array(onset), seqs=np.array(seqs, dtype=object),
                 onsets=np.array(onsets))

    mf = None
    if "meanfield" in METHODS or "point" in METHODS:
        t0 = time.time()
        mf = be.invert_meanfield(seqs, T=T, init="prior", n_jobs=N_JOBS)
        dt = time.time() - t0
        saved.update(mu_map=mf["mu_map"], mu0=mf["mu0"], lam0=mf["lam0"], n_info=mf["n_info"])
        metrics["point estimate"] = score(A, W, mf["mu_map"], free, onset)
        print(f"  point estimate    {metrics['point estimate']}", flush=True)
        if "meanfield" in METHODS:
            metrics["mean-field"] = score(A, W, mf["mu"], free, onset, mf["lam"])
            metrics["mean-field"].update(seconds=dt, converged=int(mf["converged"].sum()),
                                         median_alternations=float(np.median(mf["alternations"])))
            saved.update(mu_mf=mf["mu"], lam_mf=mf["lam"])
            print(f"  mean-field        {metrics['mean-field']}", flush=True)
            plot_blocks(A, W, mf["mu"], mf["lam"], out / "meanfield_state_blocks.png", f"{case}, mean-field")

    if "fullcov" in METHODS:
        t0 = time.time()
        fc = be.invert_fullcov(seqs, T=T, n_jobs=N_JOBS)
        dt = time.time() - t0
        metrics["full covariance"] = score(A, W, fc["mu"], free, onset, fc["lam"])
        cors = correlations(fc["Sigma"])
        metrics["full covariance"].update(
            seconds=dt, converged=int(fc["converged"].sum()), max_gradient=float(fc["grad"].max()),
            median_alternations=float(np.median(fc["alternations"])),
            share_abs_correlation_above_0_5=float(np.mean(np.abs(cors) > 0.5)),
            max_abs_correlation=float(np.abs(cors).max()))
        saved.update(mu_fc=fc["mu"], lam_fc=fc["lam"], Sigma_fc=np.array(fc["Sigma"], dtype=object))
        print(f"  full covariance   {metrics['full covariance']}", flush=True)
        plot_blocks(A, W, fc["mu"], fc["lam"], out / "fullcov_state_blocks.png", f"{case}, full covariance")
        recruited = [i for i in range(N) if A[i].sum() >= 2 and i not in onset]
        plot_correlations(fc["Sigma"], free, A, [onset[0], recruited[0] if recruited else 2],
                          out / "fullcov_correlations.png", case)
        if mf is not None and "meanfield" in METHODS:
            ratio = fc["lam"][free] / mf["lam"][free]
            metrics["sd_ratio_full_over_meanfield"] = {"median": float(np.median(ratio)), "max": float(ratio.max())}
            plot_comparison(A, W, mf, fc, free, out / "fullcov_vs_meanfield.png",
                            f"{case}: full-covariance vs mean-field posterior")

    (out / "bayes_metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez(out / "bayes_results.npz", **saved)
    print(f"  results written to {out}", flush=True)
    return metrics


def main():
    A, W, theta = demo.build_ground_truth()
    print(f"N = {demo.N} {NET_LABEL}: {int(A.sum())} edges, SOZ {demo.ONSET}; methods {METHODS}; "
          f"{N_JOBS} processes")
    for n in NSZ:
        run_case(A, W, theta, n)


if __name__ == "__main__":
    main()
