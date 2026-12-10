"""Simulate the discrete seizure propagation model and recover its couplings.

Builds a ground-truth directed network with a seizure onset zone, simulates several
seizures, fits W by L-BFGS split over target channels (Section 2) and compares.
Figures are written to ./results/N<channels>/. The number of channels is set by the
environment variable POTTS_N (default 20), e.g. POTTS_N=40 python3 run_potts_demo.py.
POTTS_NET=reciprocal adds feedback connections to the feed-forward network; figures then
go to ./results/N<channels>_reciprocal/. POTTS_NET=multifocal uses the same feedback network
and also gives the channels that project back into the SOZ a raised resting propensity to
seize, so that seizures start in several regions (./results/N<channels>_multifocal/).
POTTS_NET=twonetworks / threenetworks splits the channels into two / three feed-forward
networks, each with its own SOZ, joined only by weak cross-links in both directions between
every pair (./results/N<channels>_twonetworks/, ..._threenetworks/).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import seizure_propagation as pm
from seizure_propagation import ALPHA, BETA, GAMMA

rng = np.random.default_rng(1)
T = 1.0
NETWORK = os.environ.get("POTTS_NET", "feedforward")  # feedforward, reciprocal, multifocal, twonetworks, threenetworks
N = int(os.environ.get("POTTS_N", 20))
SOZ_SIZE = int(os.environ.get("POTTS_SOZ", 2))       # onset channels per network (1 or 2)
RECIPROCAL_FRACTION = 0.3   # reciprocal network: share of edges that also get the reverse edge
N_SOZ_FEEDBACK = 2          # reciprocal network: edges from non-SOZ channels back into the SOZ
REST_BETA_FEEDBACK = -6.0   # multifocal network: resting onset log-odds of channels feeding back into the SOZ
OUT_DIR = Path(__file__).parent / "results" / (f"N{N}" + ("" if NETWORK == "feedforward" else f"_{NETWORK}")
                                               + ("" if SOZ_SIZE == 2 else f"_soz{SOZ_SIZE}"))
# Multi-network case: channels split into consecutive groups, each with a SOZ at its start.
N_NETWORKS = {"twonetworks": 2, "threenetworks": 3}.get(NETWORK, 1)
GROUPS = np.array_split(np.arange(N), N_NETWORKS)
SOZ_GROUPS = GROUPS
ONSET = [int(g[k]) for g in SOZ_GROUPS for k in range(SOZ_SIZE)]   # seizure onset zone(s)
N_CROSS = 1             # multi-network: weak cross-links in each direction between each pair
# Strength of a cross-link, tuned so that ~10% of seizures spread beyond their own network.
CROSS_C = float(os.environ.get("POTTS_CROSS_C", {(2, 2, 20): 4.5, (3, 2, 20): 3.75, (3, 1, 20): 4.5, (3, 2, 40): 4.25}
                                               .get((N_NETWORKS, SOZ_SIZE, N), 0.0)))
# Resting onset log-odds of the SOZ. Two networks: onsets are made rare so that inter-ictal
# intervals are much longer than seizures and the networks do not co-seize by chance.
REST_BETA_SOZ = -8.0 if N_NETWORKS > 1 else -5.0
NON_SOZ_ONSET_SHARE = 0.11   # share of spontaneous onsets outside the SOZ, kept fixed across N
RIDGE = 0.1             # Gaussian prior on the couplings W_ij (i != j) for the L-BFGS fit, sd = 1/sqrt(RIDGE)
RIDGE_DIAG = 0.01       # weaker prior on the diagonal blocks W_ii (own excitability and persistence)
N_SEIZURES = 20
N_STEPS = 150           # steps recorded after onset


# ---------------------------------------------------------------------------
# Region annotation for multi-network models (network 1, 2, ...)
# ---------------------------------------------------------------------------
REGION_NAMES = [f"network {k + 1}" for k in range(len(GROUPS))]
REGION_COLORS = ["#4c72b0", "#dd8452", "#55a868", "#8172b3", "#937860"]


def regions():
    """(name, first channel, last channel, colour) per region; empty for a single network."""
    if len(GROUPS) < 2:
        return []
    return [(n, int(g[0]), int(g[-1]), c) for n, g, c in zip(REGION_NAMES, GROUPS, REGION_COLORS)]


def mark_regions_matrix(ax):
    """Coloured bars on the top (source) and left (target) edges of an N x N map, plus boundaries."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    for name, a, b, col in regions():
        ax.plot([-0.5, -0.5], [a - 0.5, b + 0.5], color=col, lw=5, solid_capstyle="butt",
                clip_on=False, zorder=5)
        ax.plot([a - 0.5, b + 0.5], [-0.5, -0.5], color=col, lw=5, solid_capstyle="butt",
                clip_on=False, zorder=5)
        if a > 0:
            ax.axhline(a - 0.5, color="k", lw=0.6, alpha=0.5)
            ax.axvline(a - 0.5, color="k", lw=0.6, alpha=0.5)
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def mark_regions_raster(ax):
    """Coloured bar and name per region on the right edge of a channel raster, plus boundaries."""
    tr = ax.get_yaxis_transform()                    # x in axes coordinates, y in channels
    for name, a, b, col in regions():
        ax.plot([1.0, 1.0], [a - 0.5, b + 0.5], color=col, lw=5, solid_capstyle="butt",
                transform=tr, clip_on=False, zorder=5)
        ax.text(1.012, (a + b) / 2, name, transform=tr, va="center", ha="left", fontsize=8, color=col)
        if a > 0:
            ax.axhline(a - 0.5, color="k", lw=0.6, alpha=0.5)


def shade_regions_bars(ax):
    """Light background per region behind a per-channel bar plot."""
    for name, a, b, col in regions():
        ax.axvspan(a - 0.5, b + 0.5, color=col, alpha=0.10, zorder=0, lw=0)


def region_legend(fig, **kw):
    """Figure legend for the region colours (no-op for a single network)."""
    from matplotlib.patches import Patch
    if regions():
        fig.legend(handles=[Patch(color=c, label=n) for n, _, _, c in regions()],
                   frameon=False, ncol=len(regions()), fontsize=8, **kw)


def build_ground_truth():
    # Directed adjacency A[i, j] = 1 if j drives i: a feed-forward spread from the onset
    # zone plus a few random extra edges.
    A = np.zeros((N, N))
    for g in SOZ_GROUPS:
        # Each channel after the SOZ receives two inputs from earlier channels of its network
        # (only one is available for the first channel after a single-channel SOZ).
        for k in range(SOZ_SIZE, len(g)):
            A[g[k], g[rng.choice(k, size=min(2, k), replace=False)]] = 1
        if SOZ_SIZE == 2:
            A[g[1], g[0]] = A[g[0], g[1]] = 1
    cross = np.zeros((N, N), bool)
    if N_NETWORKS > 1:
        # Rare interaction: weak links in each direction between non-SOZ channels of each pair.
        for a, b in [(a, b) for a in range(N_NETWORKS) for b in range(N_NETWORKS) if a != b]:
            src, dst = GROUPS[a], GROUPS[b]
            for _ in range(N_CROSS):
                j, i = rng.choice(src[SOZ_SIZE:]), rng.choice(dst[SOZ_SIZE:])
                A[i, j] = 1
                cross[i, j] = True
    if NETWORK in ("reciprocal", "multifocal"):
        # Feedback: reverse a fraction of the feed-forward edges, and let a few channels
        # outside the SOZ project back into it.
        ff = [(i, j) for i, j in zip(*np.nonzero(A)) if not (i in ONSET and j in ONSET)]
        for k in rng.choice(len(ff), size=int(round(RECIPROCAL_FRACTION * len(ff))), replace=False):
            i, j = ff[k]
            A[j, i] = 1
        others = [k for k in range(N) if k not in ONSET]
        for k in rng.choice(others, size=N_SOZ_FEEDBACK, replace=False):
            A[rng.choice(ONSET), k] = 1
    np.fill_diagonal(A, 0)

    # Self blocks are written directly in the reference gauge (Eq. 9): rows = target state s
    # relative to alpha, columns = own current state r. The alpha column is the resting
    # propensity (network at baseline); the beta and gamma columns set seizure and postictal
    # persistence and are the same for every N.
    soz = np.zeros(N, bool)
    soz[ONSET] = True
    # Multifocal network: channels that project back into the SOZ are themselves more
    # excitable and can start seizures spontaneously (secondary onset regions).
    feedback = np.zeros(N, bool)
    if NETWORK == "multifocal":
        feedback = A[ONSET].any(axis=0) & ~soz
    rest_beta_soz = REST_BETA_SOZ
    # Non-SOZ resting log-odds chosen so that, whatever N, the non-SOZ channels together
    # start a fixed share of spontaneous seizures: n_o p_o / (n_s p_s) = q / (1 - q).
    q = NON_SOZ_ONSET_SHARE
    rest_beta_other = rest_beta_soz + np.log(soz.sum() * q / ((1 - q) * (~soz).sum()))
    # Lowering the resting propensity also makes recruitment harder. Compensate on every
    # incoming edge so that recruitment by one seizing neighbour is as likely as at N = 10.
    rest_beta_ref = -5.0 + np.log(2 * q / ((1 - q) * 8))   # N = 10, 2-channel SOZ at -5
    recruit_boost = rest_beta_ref - rest_beta_other              # >= 0 for N >= 10
    W = np.zeros((N, N, 3, 3))
    for i in range(N):
        if soz[i]:
            W[i, i] = [[0.0, 0.0, 0.0],
                       [rest_beta_soz, 4.0, -7.0],
                       [-10.0, 1.0, 0.0]]
        else:
            # Recruited channels must enter beta before gamma: keep gamma 1.5 below beta at rest.
            rest = REST_BETA_FEEDBACK if feedback[i] else rest_beta_other
            W[i, i] = [[0.0, 0.0, 0.0],
                       [rest, 0.5, -10.5],
                       [min(-10.0, rest - 1.5), 1.0, 0.0]]
    # A seizing neighbour pushes towards beta and, equally, towards gamma: it recruits
    # baseline channels without prolonging seizure in channels already seizing.
    # In the reference gauge an edge adds 2 * W[i, j, BETA, BETA] to the beta (and gamma) field
    # of channel i, hence the boost is split in half.
    c = 3.0
    for i, j in zip(*np.nonzero(A)):
        W[i, j, BETA, BETA] = c * (1 + 0.5 * rng.random()) + (recruit_boost / 2 if not soz[i] else 0.0)
        if cross[i, j]:
            W[i, j, BETA, BETA] = CROSS_C
        W[i, j, GAMMA, BETA] = W[i, j, BETA, BETA]
        W[i, j, ALPHA, BETA] = -W[i, j, BETA, BETA]
    theta = np.zeros((N, 3))
    W, theta = pm.reference_gauge(W, theta)        # Eq. (9)
    build_ground_truth.cross = cross
    return A, W, theta


def simulate_seizures(W, theta):
    """Each recording starts at baseline (all alpha) and runs until a seizure starts
    spontaneously, then continues N_STEPS past onset. The full pre-ictal baseline is kept."""
    seqs, onsets = [], []
    for _ in range(N_SEIZURES):
        seq, k = pm.simulate_until_onset(W, theta, N_STEPS, T, rng=rng)
        seqs.append(seq)
        onsets.append(k)
    return seqs, onsets


def plot_rasters(seqs, onsets, path, n_show=4, n_pre_show=40):
    """Rasters aligned to seizure onset (step 0), showing up to n_pre_show pre-ictal steps."""
    cmap = ListedColormap(["#e8e8e8", "#c0392b", "#2c6fbb"])
    fig, axes = plt.subplots(n_show, 1, figsize=(9, 1.6 * n_show), sharex=True)
    for ax, seq, k in zip(axes, seqs, onsets):
        start = max(0, k - n_pre_show)
        ax.imshow(seq[start:].T, aspect="auto", cmap=cmap, vmin=0, vmax=2,
                  interpolation="nearest", extent=(start - k - 0.5, len(seq) - k - 0.5, N - 0.5, -0.5))
        ax.axvline(-0.5, color="k", lw=0.8, ls="--")
        mark_regions_raster(ax)
        first = np.flatnonzero(seq[k] == BETA)
        ax.set_ylabel("channel")
        ax.set_title(f"baseline for {k} steps, onset in channel(s) {', '.join(map(str, first))}",
                     fontsize=9, loc="left")
    axes[-1].set_xlim(-n_pre_show - 0.5, N_STEPS + 0.5)
    axes[-1].set_xlabel("steps relative to seizure onset")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(k)) for k in range(3)]
    fig.legend(handles, pm.STATE_NAMES, loc="upper right", ncol=3, frameon=False)
    fig.suptitle("Simulated seizures from baseline (rows = channels)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_recovery(A, W_true, W_fit, hist, path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))

    ax = axes[0]
    x = np.arange(N)
    ax.bar(x, hist["loss_i"], color="#7f7f7f", label="fitted loss $\\mathcal{L}_i / M$")
    ax.scatter(x, hist["floor_i"], color="#c0392b", marker="_", s=120, lw=2,
               label="entropy floor (Eq. 16)", zorder=3)
    ax.set_xlabel("target channel i")
    ax.set_ylabel("loss / M")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Per-channel L-BFGS ({hist['nit_i'].min()}-{hist['nit_i'].max()} iterations)")

    ax = axes[1]
    off = ~np.eye(N, dtype=bool)
    ax.scatter(W_true[off].ravel(), W_fit[off].ravel(), s=6, alpha=0.5, label="off-diagonal")
    idx = np.arange(N)
    ax.scatter(W_true[idx, idx].ravel(), W_fit[idx, idx].ravel(), s=10, alpha=0.8, label="diagonal")
    lim = np.abs(np.concatenate([W_true.ravel(), W_fit.ravel()])).max() * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8)
    ax.set_xlabel("true")
    ax.set_ylabel("fitted")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("W (reference gauge)")

    for ax, Wm, title in [(axes[2], W_true, "true ||W_ij||_F"), (axes[3], W_fit, "fitted ||W_ij||_F")]:
        S = np.sqrt((Wm ** 2).sum(axis=(2, 3)))
        np.fill_diagonal(S, np.nan)
        im = ax.imshow(S, cmap="viridis")
        mark_regions_matrix(ax)
        ax.set_xlabel("source j")
        ax.set_ylabel("target i")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    ys, xs = np.nonzero(A)
    axes[3].scatter(xs, ys, marker="s", facecolors="none", edgecolors="w", s=40, lw=0.8)

    fig.tight_layout()
    region_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_state_blocks(W_true, W_fit, path, targets=(BETA, GAMMA),
                      sources=(ALPHA, BETA, GAMMA), gauge_note=""):
    """N x N maps of W_ij^{sr} for s in `targets`, r in `sources`: true left, fitted right.

    In the reference gauge the target-alpha row vanishes, and the source-alpha column is
    nonzero only on the diagonal (the resting propensity W_ii^{s alpha}).
    """
    sym = ["\\sigma_b", "\\sigma_s", "\\sigma_p"]
    p, q = len(targets), len(sources)
    vmax = np.abs(np.concatenate([W_true.ravel(), W_fit.ravel()])).max()
    fig, axes = plt.subplots(p, 2 * q + 1, figsize=(2.7 * (2 * q + 0.25), 2.75 * p),
                             gridspec_kw={"width_ratios": [1] * q + [0.25] + [1] * q})
    for ax in axes[:, q]:
        ax.axis("off")
    for col0, Wm, label in [(0, W_true, "true"), (q + 1, W_fit, "fitted")]:
        for a, s in enumerate(targets):
            for b, r in enumerate(sources):
                ax = axes[a, col0 + b]
                im = ax.imshow(Wm[:, :, s, r], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                mark_regions_matrix(ax)
                ax.set_title(f"{label}  $W_{{ij}}^{{{sym[s]}{sym[r]}}}$", fontsize=10, pad=8)
                ax.set_xticks([])
                ax.set_yticks([])
                if b == 0:
                    ax.set_ylabel("target i")
                if a == p - 1:
                    ax.set_xlabel("source j")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    fig.suptitle("$W_{ij}^{sr}$: drive of channel i towards s (relative to $\\sigma_b$) when channel j "
                 f"is in state r{gauge_note}", x=0.02, ha="left")
    region_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_resting(W_true, W_fit, path, states=(BETA, GAMMA)):
    """Diagonal resting entries W_ii^{s alpha}, true vs fitted, one panel per target state.

    W_ii^{beta alpha} is the log-odds of spontaneous onset with the network at baseline.
    """
    sym = ["\\sigma_b", "\\sigma_s", "\\sigma_p"]
    idx = np.arange(N)
    rest_true = W_true[idx, idx, :, ALPHA]
    rest_fit = W_fit[idx, idx, :, ALPHA]
    x = np.arange(N)
    w = 0.38
    fig, axes = plt.subplots(1, len(states), figsize=(4.7 * len(states), 3.6), sharey=True)
    for s, ax in zip(states, np.atleast_1d(axes)):
        shade_regions_bars(ax)
        for i in ONSET:
            ax.axvspan(i - 0.5, i + 0.5, color="#f3d9d6", zorder=0)
        ax.bar(x - w / 2, rest_true[:, s], w, color="#7f7f7f", label="true")
        ax.bar(x + w / 2, rest_fit[:, s], w, color="#2c6fbb", label="fitted")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x if N <= 15 else x[::2])
        ax.set_xlabel("channel i")
        ax.set_title(f"$W_{{ii}}^{{{sym[s]}\\sigma_b}}$")
    np.atleast_1d(axes)[0].set_ylabel("log-odds vs $\\sigma_b$, network at rest")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.suptitle("Resting propensity of each channel (shaded: seizure onset zone)", x=0.02, ha="left")
    fig.tight_layout()
    region_legend(fig, loc="upper right", bbox_to_anchor=(1.0, 1.02))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    out = OUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    A, W_true, th_true = build_ground_truth()
    off = ~np.eye(N, dtype=bool)
    print(f"network: {NETWORK}, {int(A.sum())} edges, "
          f"{int((A * A.T)[off].sum() // 2)} reciprocal pairs, "
          f"{int(A[np.ix_(ONSET, [k for k in range(N) if k not in ONSET])].sum())} edges into the SOZ")
    seqs, onsets = simulate_seizures(W_true, th_true)
    all_states = np.concatenate(seqs)
    print("state occupancy (baseline, seizure, postictal):",
          np.round(np.bincount(all_states.ravel(), minlength=3) / all_states.size, 3))
    first = np.concatenate([np.flatnonzero(seq[k] == BETA) for seq, k in zip(seqs, onsets)])
    print("steps at baseline before onset:", onsets)
    print("onset channel counts:", np.bincount(first, minlength=N))
    p = pm.onset_probability(W_true, th_true, T)
    print(f"expected share of spontaneous onsets in the SOZ: {p[ONSET].sum() / p.sum():.2f}")
    fb = [k for k in range(N) if k not in ONSET and A[ONSET, k].any()]
    if N_NETWORKS > 1:
        multi = [sum((seq[:, g] == BETA).any() for g in GROUPS) > 1 for seq in seqs]
        print(f"cross-links {[tuple(map(int, e)) for e in np.argwhere(build_ground_truth.cross)]}: "
              f"{sum(multi)} of {len(seqs)} recordings involve more than one network")
    if NETWORK == "multifocal":
        print(f"channels feeding back into the SOZ {fb}: expected onset share {p[fb].sum() / p.sum():.2f}")
    plot_rasters(seqs, onsets, out / "potts_simulated_seizures.png")

    W_fit, th_fit, hist = pm.fit(seqs, T=T, method="lbfgs", ridge=RIDGE, ridge_diag=RIDGE_DIAG,
                                 n_iter=20000, verbose=True)
    print(f"M = {hist['M']} transitions, |Omega'| = {hist['K']} distinct input configurations")
    print(f"final loss/M = {hist['loss'][-1]:.5f}, entropy floor = {hist['floor']:.5f}, "
          f"all channels converged: {hist['converged']}")
    r = np.corrcoef(W_true.ravel(), W_fit.ravel())[0, 1]
    print(f"corr(W_true, W_fit) = {r:.3f}")

    S_true = np.sqrt((W_true ** 2).sum(axis=(2, 3)))
    S_fit = np.sqrt((W_fit ** 2).sum(axis=(2, 3)))
    off = ~np.eye(N, dtype=bool)
    print(f"edge strength: true edges mean {S_fit[off & (A > 0)].mean():.2f}, "
          f"non-edges mean {S_fit[off & (A == 0)].mean():.2f}")
    plot_recovery(A, W_true, W_fit, hist, out / "potts_recovery.png")
    # Both true and fitted parameters are in the reference gauge (Eq. 9): theta = 0, the
    # target-alpha row vanishes, and off-diagonal blocks are zero between unconnected channels.
    plot_state_blocks(W_true, W_fit, out / "potts_state_blocks.png",
                      gauge_note="  [reference gauge]")
    plot_resting(W_true, W_fit, out / "potts_resting_propensity.png")
    print("spontaneous onset P(alpha->beta | all baseline)")
    print("  true  :", np.round(pm.onset_probability(W_true, th_true, T), 4))
    print("  fitted:", np.round(pm.onset_probability(W_fit, th_fit, T), 4))
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
