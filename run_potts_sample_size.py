"""How many seizures are needed to recover W?

For each number of seizures, simulate that many single-seizure recordings from the demo
ground truth (each starts at baseline, runs to spontaneous onset and on until the whole
network is back at baseline), fit W in the reference gauge, and measure
    - ||W_fit - W_true||_F,
    - whether the seizure onset zone is identified: the two channels with the largest fitted
      onset log-odds W_ii^{beta alpha} are exactly the true SOZ (compared with counting which
      channel enters beta first in each seizure),
    - how well true edges are separated from non-edges by ||W_ij||_F (ROC AUC).
Figures are written to the demo's OUT_DIR (./results/N<channels>[_<network>]/).
Run on its own it studies the same ground-truth network as run_simulation_study.py.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

import seizure_propagation as pm
from seizure_propagation import ALPHA, BETA, GAMMA
from math import comb

from run_potts_demo import (N, N_NETWORKS, NETWORK, ONSET, OUT_DIR, T, build_ground_truth,
                            mark_regions_matrix, region_legend)

N_SEIZURES = [1, 5, 10, 20, 40, 80]
N_REPEATS = 50          # independent simulated data sets per number of seizures
RIDGE = 0.1             # Gaussian prior on W_ij (i != j), sd = 1/sqrt(RIDGE); best of a scan over 0.01-1
# Weaker prior on the diagonal blocks. With the same prior, shrinking strong couplings pushes
# recruitment into the target's own excitability W_ii^{beta alpha} and blurs the SOZ ranking.
RIDGE_DIAG = 0.01


def simulate_data(W, theta, n, rng):
    """Returns the recordings and, per seizure, the channels in beta at onset."""
    seqs, first = [], []
    for _ in range(n):
        seq, k = pm.simulate_one_seizure(W, theta, T, rng=rng)
        seqs.append(seq)
        first.append(np.flatnonzero(seq[k] == BETA))
    return seqs, first


def top_k(score, k, rng):
    """Indices of the k largest scores, ties broken at random."""
    return set(np.argsort(-(score + 1e-9 * rng.random(len(score))))[:k])


def soz_identified(W_fit, first, rng):
    """(model, first-onset count): True if the top-|SOZ| channels are exactly the SOZ."""
    soz = set(ONSET)
    idx = np.arange(N)
    onset = np.nan_to_num(W_fit[idx, idx, BETA, ALPHA], nan=-np.inf)   # removed channels rank last
    model = top_k(onset, len(soz), rng) == soz
    counts = np.bincount(np.concatenate(first), minlength=N).astype(float)
    empirical = top_k(counts, len(soz), rng) == soz
    return model, empirical


def direction_accuracy(W_fit, A):
    """Share of one-way edges j -> i (A[i, j] = 1, A[j, i] = 0) with ||W_ij||_F > ||W_ji||_F."""
    S = np.sqrt((np.nan_to_num(W_fit) ** 2).sum(axis=(2, 3)))
    one_way = (A > 0) & (A.T == 0)
    return (S > S.T)[one_way].mean()


def feedback_edges(A):
    """Edges against the feed-forward order (source j > target i), excluding the SOZ pair."""
    fb = np.triu(A, 1) > 0
    fb[np.ix_(ONSET, ONSET)] = False
    return fb


def edge_auc(W_fit, A, subset=None):
    """ROC AUC of ||W_ij||_F (i != j) for true edges vs non-edges (Mann-Whitney U).

    subset restricts the true edges (e.g. to feedback edges); non-edges are always all of them.
    """
    off = ~np.eye(N, dtype=bool)
    S = np.sqrt((np.nan_to_num(W_fit) ** 2).sum(axis=(2, 3)))   # removed channels: strength 0
    pos_mask = off & (A > 0) if subset is None else subset
    if not pos_mask.any():
        return np.nan
    pos, neg = S[pos_mask], S[off & (A == 0)]
    return ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (
        len(pos) * len(neg))


def block_norms(W):
    """Frobenius norms of all of W, of the diagonal blocks and of the off-diagonal blocks."""
    idx = np.arange(N)
    total = np.linalg.norm(W)
    diag = np.linalg.norm(W[idx, idx])
    return np.array([total, diag, np.sqrt(total ** 2 - diag ** 2)])


def errors(W_fit, W_true):
    """Relative errors ||W_fit - W_true||_F / ||W_true||_F for all, diagonal, off-diagonal.

    Incoming blocks of removed (silent) channels are not estimated and are scored as 0.
    """
    return block_norms(np.nan_to_num(W_fit) - W_true) / block_norms(W_true)


def plot_maps(W_true, fits, path):
    """Columns: truth and one fitted example per number of seizures."""
    cols = [("true", W_true)] + [(f"{n} seizure{'s' * (n > 1)}", fits[n]) for n in N_SEIZURES]
    rows = [("$W_{ij}^{\\sigma_s\\sigma_s}$", lambda Wm: Wm[:, :, BETA, BETA]),
            ("$W_{ij}^{\\sigma_p\\sigma_s}$", lambda Wm: Wm[:, :, GAMMA, BETA]),
            ("$\\|W_{ij}\\|_F$, $i \\neq j$", lambda Wm: np.where(np.eye(N, dtype=bool), np.nan,
                                                               np.sqrt((Wm ** 2).sum(axis=(2, 3)))))]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.1 * len(cols) + 1, 2.2 * len(rows)))
    for r, (rlabel, get) in enumerate(rows):
        vals = [get(Wm) for _, Wm in cols]
        if r < 2:
            vmax = np.nanmax(np.abs(vals[0])) * 1.2
            kw = dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        else:
            kw = dict(cmap="viridis", vmin=0, vmax=np.nanmax(vals[0]) * 1.2)
        for c, ((clabel, _), v) in enumerate(zip(cols, vals)):
            ax = axes[r, c]
            im = ax.imshow(v, **kw)
            mark_regions_matrix(ax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(clabel, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{rlabel}\ntarget i")
            if r == len(rows) - 1:
                ax.set_xlabel("source j")
        fig.colorbar(im, ax=axes[r, :].tolist(), fraction=0.012, pad=0.01)
    fig.suptitle("Recovered couplings vs number of seizures (one example data set each)",
                 x=0.02, ha="left")
    region_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_curve(err, W_true, path):
    """err: (len(N_SEIZURES), N_REPEATS, 3) relative errors (total, diagonal, off-diagonal)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.array(N_SEIZURES)
    styles = [("all of W", "k", "o"), ("diagonal blocks $W_{ii}$", "#c0392b", "s"),
              ("off-diagonal blocks $W_{ij}$", "#2c6fbb", "^")]
    for k, (label, color, marker) in enumerate(styles):
        m = err[:, :, k].mean(axis=1)
        sd = err[:, :, k].std(axis=1)
        ax.plot(x, m, marker=marker, color=color, label=label)
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.text(x[-1], 1.0, "error of $W_{fit} = 0$  ", va="bottom", ha="right", color="grey", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(x)
    ax.set_xlabel("number of seizures")
    ax.set_ylabel("$\\|W_{fit} - W_{true}\\|_F \\,/\\, \\|W_{true}\\|_F$")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False)
    ax.set_title(f"Estimation error (mean ± sd over {N_REPEATS} data sets, "
                 f"ridge = {RIDGE}, diagonal {RIDGE_DIAG})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_identification(soz_model, soz_emp, auc, path):
    """soz_*: (len(N_SEIZURES), N_REPEATS) bool; auc: (len(N_SEIZURES), N_REPEATS)."""
    x = np.array(N_SEIZURES)
    R = soz_model.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

    ax = axes[0]
    for data, label, color, marker in [(soz_model, "model: largest $W_{ii}^{\\sigma_s\\sigma_b}$", "k", "o"),
                                       (soz_emp, "count of first channel in $\\sigma_s$", "#c0392b", "s")]:
        p = data.mean(axis=1)
        se = np.sqrt(p * (1 - p) / R)
        ax.plot(x, p, marker=marker, color=color, label=label)
        ax.fill_between(x, np.clip(p - se, 0, 1), np.clip(p + se, 0, 1), color=color, alpha=0.15, lw=0)
    n_sets = comb(N, len(ONSET))
    ax.axhline(1 / n_sets, color="grey", ls="--", lw=0.8)
    ax.text(x[-1], 1 / n_sets, f"chance (1/{n_sets})  ", va="bottom", ha="right", color="grey", fontsize=9)
    ax.set_ylabel(f"P(all {len(ONSET)} SOZ channels ranked top {len(ONSET)})")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Seizure onset zone identified", fontsize=10)
    ax.legend(frameon=False, loc="center right")

    ax = axes[1]
    m, sd = auc.mean(axis=1), auc.std(axis=1)
    ax.plot(x, m, marker="o", color="#2c6fbb")
    ax.fill_between(x, m - sd, m + sd, color="#2c6fbb", alpha=0.15, lw=0)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.text(x[-1], 0.5, "chance  ", va="bottom", ha="right", color="grey", fontsize=9)
    ax.set_ylabel("ROC AUC, true edges vs non-edges")
    ax.set_ylim(0.4, 1.01)
    ax.set_title("Network edges identified by $\\|W_{ij}\\|_F$", fontsize=10)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(x)
        ax.set_xlabel("number of seizures")
    fig.suptitle(f"Identification vs number of seizures ({R} simulated data sets each)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(out=None, ground_truth=None):
    """ground_truth: (A, W, theta) to study; built from the demo generator if not given."""
    out = OUT_DIR if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    A, W_true, th_true = build_ground_truth() if ground_truth is None else ground_truth
    rng = np.random.default_rng(2026)

    shape = (len(N_SEIZURES), N_REPEATS)
    err = np.zeros(shape + (3,))
    soz_model, soz_emp, auc = np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape)
    direction = np.zeros(shape)
    auc_fb = np.zeros(shape)
    # Edges of special interest: cross-links between the two networks, otherwise feedback edges.
    fb_mask = build_ground_truth.cross if N_NETWORKS > 1 else feedback_edges(A)
    fb_name = "cross-link AUC" if N_NETWORKS > 1 else "feedback-edge AUC"
    examples = {}
    for a, n in enumerate(N_SEIZURES):
        t0 = time.time()
        data = [simulate_data(W_true, th_true, n, rng) for _ in range(N_REPEATS)]
        # Data sets are fitted in parallel; each fit is split exactly by target channel.
        fits = Parallel(n_jobs=-1)(
            delayed(pm.fit)(seqs, T=T, method="lbfgs", ridge=RIDGE, ridge_diag=RIDGE_DIAG, n_iter=20000,
                            drop_silent=True)
            for seqs, _ in data)
        n_trans, n_silent = [], []
        for rep, ((seqs, first), (W_fit, _, hist)) in enumerate(zip(data, fits)):
            n_silent.append(len(hist["silent"]))
            err[a, rep] = errors(W_fit, W_true)
            soz_model[a, rep], soz_emp[a, rep] = soz_identified(W_fit, first, rng)
            auc[a, rep] = edge_auc(W_fit, A)
            direction[a, rep] = direction_accuracy(W_fit, A)
            auc_fb[a, rep] = edge_auc(W_fit, A, fb_mask)
            n_trans.append(hist["M"])
            if rep == 0:
                examples[n] = W_fit
        m, sd = err[a, :, 0].mean(), err[a, :, 0].std()
        print(f"{n:3d} seizures: {np.mean(n_trans):7.0f} transitions, "
              f"{np.mean(n_silent):4.1f} silent channels removed, "
              f"relative error = {m:.2f} ± {sd:.2f} "
              f"(diag {err[a, :, 1].mean():.2f}, off-diag {err[a, :, 2].mean():.2f}) | "
              f"SOZ found: model {soz_model[a].mean():.2f}, first-onset {soz_emp[a].mean():.2f} | "
              f"edge AUC {auc[a].mean():.3f} ± {auc[a].std():.3f} | "
              f"direction {direction[a].mean():.2f} | {fb_name} {np.nanmean(auc_fb[a]) if fb_mask.any() else np.nan:.3f} [{time.time() - t0:.0f}s]", flush=True)

    print(f"N = {N} channels, {int(A.sum())} edges, ||W_true||_F (all, diag, off-diag) = "
          f"{np.round(block_norms(W_true), 1)}")
    plot_maps(W_true, examples, out / "potts_sample_size_maps.png")
    plot_error_curve(err, W_true, out / "potts_sample_size_error.png")
    plot_identification(soz_model, soz_emp, auc, out / "potts_sample_size_identification.png")
    np.savez(out / "potts_sample_size_results.npz", n_seizures=N_SEIZURES, err=err,
             soz_model=soz_model, soz_empirical=soz_emp, edge_auc=auc,
             direction=direction, edge_auc_feedback=auc_fb)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
