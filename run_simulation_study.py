"""Simulation study of the paper for one ground-truth network.

Runs, in one process and in this order (the order fixes the random draws, so the
numbers and figures of the paper are reproduced):
  1. the ground-truth network (generator seeded in run_potts_demo.py) and 20 simulated
     recordings: potts_simulated_seizures.png;
  2. the ground-truth summary of the "Ground-truth networks" table (network_summary.json):
     edges, SOZ size, resting onset log-odds of SOZ and other channels (W_ii^{sigma_s sigma_b}),
     median seizure length (steps from onset until every channel is back at baseline) and
     median number of channels recruited (channels that enter sigma_s at least once), over
     200 single-seizure recordings from a separate generator;
  3. the sample-size study of run_potts_sample_size.py: potts_sample_size_maps.png,
     potts_sample_size_error.png, potts_sample_size_identification.png and
     potts_sample_size_results.npz.
All three steps use the same ground-truth network.

Usage, with the network set by environment variables as in run_potts_demo.py:
    POTTS_N=10 python3 run_simulation_study.py
    POTTS_N=20 python3 run_simulation_study.py
    POTTS_N=40 python3 run_simulation_study.py
    POTTS_N=40 POTTS_NET=threenetworks python3 run_simulation_study.py
    POTTS_N=40 POTTS_NET=threenetworks POTTS_NSZ=100,200 python3 run_simulation_study.py
POTTS_NSZ sets the numbers of seizures (default 1,5,10,20,40,80); results then go to a
subfolder seizures_<n1>_<n2>/ of the network's results folder.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np

import run_potts_demo as demo
import run_potts_sample_size as ss
import seizure_propagation as pm
from seizure_propagation import ALPHA, BETA

NSZ = os.environ.get("POTTS_NSZ")


def main():
    out = demo.OUT_DIR
    if NSZ:
        ss.N_SEIZURES = [int(n) for n in NSZ.split(",")]
        out = out / ("seizures_" + "_".join(str(n) for n in ss.N_SEIZURES))
    out.mkdir(parents=True, exist_ok=True)

    # 1. Example recordings (ground truth, then simulation, from the demo's generator).
    A, W_true, th_true = demo.build_ground_truth()
    seqs, onsets = demo.simulate_seizures(W_true, th_true)
    demo.plot_rasters(seqs, onsets, out / "potts_simulated_seizures.png")

    # 2. Ground-truth summary (separate generator, does not affect the study).
    rng = np.random.default_rng(12345)
    lengths, recruited = [], []
    for _ in range(200):
        seq, k = pm.simulate_one_seizure(W_true, th_true, demo.T, rng=rng)
        lengths.append(len(seq) - 1 - k)
        recruited.append(int((seq[k:] == BETA).any(axis=0).sum()))
    rest = W_true[np.arange(demo.N), np.arange(demo.N), BETA, ALPHA]
    soz = np.zeros(demo.N, bool)
    soz[demo.ONSET] = True
    summary = dict(network=demo.NETWORK, N=demo.N, soz=int(soz.sum()), edges=int(A.sum()),
                   rho_soz=float(np.unique(rest[soz].round(2))[0]),
                   rho_o=[float(v) for v in np.unique(rest[~soz].round(2))],
                   median_length=float(np.median(lengths)),
                   median_recruited=float(np.median(recruited)))
    (out / "network_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)

    # 3. Sample-size study of the same network.
    ss.main(out, ground_truth=(A, W_true, th_true))


if __name__ == "__main__":
    main()
