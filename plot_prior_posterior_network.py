"""Figure 3 of the paper: prior and posterior network of the seizure couplings W^{sigma_s sigma_s}.

Channels are placed on the front of a sphere, in propagation order outwards from the SOZ
(one patch per network), and shown in projection. Columns: prior (every directed pair
equally uncertain, N(0, 3.2^2)); full-covariance posterior, couplings with |mu|/lambda > 1.96
(line width ~ |mu|, red positive, blue negative); ground truth. Rows: N = 40 feed-forward
network, 50 seizures; N = 40 three-network model, 50, 200 and 500 seizures.

Reads results/<case>/bayes_sz<n>/bayes_results.npz, written by run_bayes_study.py, and writes
results/prior_posterior_network.png. Cases that have not been run are left out. The rows
need
    POTTS_N=40 BAYES_NSZ=50 python3 run_bayes_study.py
    POTTS_N=40 POTTS_NET=threenetworks BAYES_NSZ=50,200,500 python3 run_bayes_study.py
(the 500-seizure case takes about 3 hours on a 10-core laptop).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parent / "results"
BETA = 1
Z_CRED = 1.96
PRIOR_SD = 1 / np.sqrt(0.1)
# (results folder, number of seizures, row label, number of networks)
CASES = [("N40", 50, "feed-forward, 50 seizures", 1),
         ("N40_threenetworks", 50, "three networks, 50 seizures", 3),
         ("N40_threenetworks", 200, "three networks, 200 seizures", 3),
         ("N40_threenetworks", 500, "three networks, 500 seizures", 3)]
GROUP_COLOURS = ["#4c72b0", "#dd8452", "#55a868"]
SOZ_COLOUR = "#c0392b"


def fibonacci_cap(n, centre, half_angle):
    """n points spread over a spherical cap around the unit vector centre."""
    k = np.arange(n) + 0.5
    cos_t = 1 - (1 - np.cos(half_angle)) * k / n            # equal-area rings from the centre out
    phi = np.pi * (1 + 5 ** 0.5) * k
    sin_t = np.sqrt(1 - cos_t ** 2)
    local = np.c_[sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t]
    c = centre / np.linalg.norm(centre)                     # rotate the z axis onto centre
    a = np.cross([0, 0, 1], c)
    s, cth = np.linalg.norm(a), c[2]
    if s < 1e-12:
        return local if cth > 0 else -local
    a /= s
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + s * K + (1 - cth) * K @ K
    return local @ R.T


def positions(groups):
    """Channels on the sphere, in channel (propagation) order outwards from the SOZ."""
    if len(groups) == 1:                                    # one network: front hemisphere, SOZ in the centre
        return fibonacci_cap(len(groups[0]), np.array([0, 0, 1.0]), np.deg2rad(80))
    xyz = np.zeros((sum(len(g) for g in groups), 3))
    centres = [(-40, -18), (40, -18), (0, 38)]              # (longitude, latitude) of each network, degrees
    for g, (lon, lat) in zip(groups, np.deg2rad(centres)):
        c = np.array([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)])
        xyz[g] = fibonacci_cap(len(g), c, np.deg2rad(30))
    return xyz


def draw_nodes(ax, xyz, groups, soz):
    colour = np.empty(len(xyz), object)
    for k, g in enumerate(groups):
        colour[g] = GROUP_COLOURS[k] if len(groups) > 1 else "#7f7f7f"
    colour[soz] = SOZ_COLOUR
    front = xyz[:, 2] >= 0
    for sel, alpha in ((~front, 0.35), (front, 1.0)):
        ax.scatter(xyz[sel, 0], xyz[sel, 1], s=28 + 22 * xyz[sel, 2].clip(0), c=list(colour[sel]),
                   edgecolors="k", linewidths=0.4, alpha=alpha, zorder=3)
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="0.8", lw=0.8, zorder=0))
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_aspect("equal")
    ax.axis("off")


def edge(ax, p, q, **kw):
    """Directed coupling from source q to target p, with a small arrow head."""
    depth = 0.5 * (p[2] + q[2])
    kw["alpha"] = kw.get("alpha", 1.0) * (0.45 + 0.55 * (depth + 1) / 2)
    ax.annotate("", xy=p[:2], xytext=q[:2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=6, shrinkA=3, shrinkB=4,
                                color=kw["color"], lw=kw["lw"], alpha=kw["alpha"]))


def main():
    cases = []
    for folder, n, name, n_net in CASES:
        path = RESULTS / folder / f"bayes_sz{n}" / "bayes_results.npz"
        if path.exists():
            cases.append((path, name, n_net))
        else:
            print(f"skipped {name}: {path.relative_to(RESULTS.parent)} not found")
    if not cases:
        raise SystemExit("no results found; run run_bayes_study.py first (see the docstring)")

    fig, axes = plt.subplots(len(cases), 3, figsize=(12, 4.2 * len(cases)), squeeze=False)
    for row, (path, name, n_net) in enumerate(cases):
        d = np.load(path, allow_pickle=True)
        mu, lam, W = (d[k][:, :, BETA, BETA] for k in ("mu_fc", "lam_fc", "W_true"))
        A, soz = d["A"], list(d["onset"])
        N = len(A)
        groups = np.array_split(np.arange(N), n_net)       # as in run_potts_demo.GROUPS
        off = ~np.eye(N, dtype=bool)
        xyz = positions(groups)

        ax = axes[row, 0]                                   # prior: every directed pair
        for i, j in zip(*np.nonzero(off)):
            if i < j:                                       # one line per pair is enough at this alpha
                ax.plot(*xyz[[i, j], :2].T, color="0.45", lw=0.3, alpha=0.12, zorder=1)
        draw_nodes(ax, xyz, groups, soz)

        ax = axes[row, 1]                                   # posterior: credibly non-zero couplings
        z = np.abs(mu) / np.where(lam > 0, lam, np.inf)
        cred = (z > Z_CRED) & off
        mmax = np.abs(mu[cred]).max()
        for i, j in sorted(zip(*np.nonzero(cred)), key=lambda e: abs(mu[e])):
            edge(ax, xyz[i], xyz[j], color="#c0392b" if mu[i, j] > 0 else "#2c7bb6",
                 lw=0.4 + 2.6 * abs(mu[i, j]) / mmax, alpha=0.85)
        draw_nodes(ax, xyz, groups, soz)
        tp, fp = int((cred & (A > 0)).sum()), int((cred & (A == 0)).sum())
        label = f"{cred.sum()} credible: {tp} true edges, {fp} other pairs"
        if n_net > 1:                                       # cross-links between networks
            g = np.zeros(N, int)
            for k, idx in enumerate(groups):
                g[idx] = k
            cross = (A > 0) & (g[:, None] != g[None, :])
            label += f"\n{int((cred & cross).sum())} of {int(cross.sum())} cross-links"
        ax.text(0, -1.2, label, ha="center", va="top", fontsize=10)

        ax = axes[row, 2]                                   # ground truth
        wmax = W[off].max()
        for i, j in zip(*np.nonzero((A > 0) & off)):
            edge(ax, xyz[i], xyz[j], color="k", lw=0.4 + 2.6 * W[i, j] / wmax, alpha=0.8)
        draw_nodes(ax, xyz, groups, soz)
        ax.text(0, -1.2, f"{int(A[off].sum())} true edges", ha="center", va="top", fontsize=10)

        axes[row, 0].text(0, -1.2, f"all {off.sum()} directed pairs, $\\mathcal{{N}}(0,\\,{PRIOR_SD:.1f}^2)$",
                          ha="center", va="top", fontsize=10)
        axes[row, 0].text(-1.25, 0, name, rotation=90, ha="center", va="center", fontsize=12)

    for ax, title in zip(axes[0], ["prior", "posterior, $|\\mu|/\\lambda > 1.96$", "ground truth"]):
        ax.set_title(title, fontsize=13)
    handles = [Line2D([], [], color="#c0392b", lw=2, label="positive coupling"),
               Line2D([], [], color="#2c7bb6", lw=2, label="negative coupling"),
               Line2D([], [], marker="o", ls="", mfc=SOZ_COLOUR, mec="k", label="SOZ channel")]
    handles += [Line2D([], [], marker="o", ls="", mfc=c, mec="k", label=f"network {k + 1}")
                for k, c in enumerate(GROUP_COLOURS)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0.02, 0.035, 1, 1))
    fig.savefig(RESULTS / "prior_posterior_network.png", dpi=200)
    plt.close(fig)
    print("written", RESULTS / "prior_posterior_network.png")


if __name__ == "__main__":
    main()
