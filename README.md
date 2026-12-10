# Internodal connectivity from seizure progression

Code for the simulation studies in

> G. K. Cooray, *Estimation of Internodal Connectivity from Seizure Progression*.

including the Bayesian estimation of the couplings (variational mean-field and
full-covariance posteriors; Section 4 and Appendix A of the paper).

> **For research use only. Not for clinical use.** See [Disclaimer](#disclaimer).

Each sEEG channel is, at each second, in one of three states: baseline (σ_b), seizure
(σ_s) or postictal (σ_p). The states evolve as a Markov chain. The transition
probabilities of each channel depend on the previous states of all channels through
directed Potts couplings `W[i, j, s, r]`, which give the drive of channel `j` in state `r`
on channel `i` towards state `s`. The couplings are estimated by maximum likelihood. This
is a convex problem that separates into one multinomial logistic regression per target
channel.

The repository contains the model, the simulation of seizure recordings and the
estimation of the couplings, and reproduces the simulation results of the paper. It
contains no patient data. The patient recordings analysed in the paper are not shared,
to protect patient confidentiality.

## Files

| file | contents |
|---|---|
| `seizure_propagation.py` | The model: local fields, softmax update, simulation of seizures, gauge fixing, and maximum-likelihood estimation of `W` (L-BFGS-B per target channel). |
| `run_potts_demo.py` | The ground-truth networks of the paper, simulation of example recordings, and a single fit with recovery plots. |
| `run_potts_sample_size.py` | Sample-size study: simulates 1–80 seizures (50 data sets each), fits `W`, and measures the coupling error, identification of the seizure onset zone (SOZ) and edge recovery (ROC AUC). |
| `run_simulation_study.py` | Runs the example recordings, the ground-truth summary and the sample-size study for one network, in the order used for the paper. |
| `run_all.sh` | Runs every simulation reported in the paper. |
| `bayesian_estimation.py` | Variational Bayesian estimation of `W` under a Gaussian prior: mean-field (factorised) posterior and full-covariance posterior (one Gaussian per target channel), with 2-D Gauss–Hermite quadrature for the softmax expectations. Also returns the point (MAP) estimate under the same prior. |
| `run_bayes_study.py` | Simulates seizures from one network and estimates `W` with the point estimate and both posteriors on the same data; scores coverage, calibration, RMSE, edge AUC and SOZ identification, and plots the posteriors. |
| `plot_bayes_summary.py` | Collects the results of `run_bayes_study.py` into a summary table and the N = 40 summary figure. |
| `plot_prior_posterior_network.py` | Figure 3: prior and posterior networks of the seizure couplings, against the ground truth. |
| `run_all_bayes.sh` | Runs the Bayesian simulations of the paper (Section 5, Figure 3; Appendix A: Table A.1, Figures A.2 and A.3). |

In the code the three states are the integers `ALPHA = 0` (σ_b, baseline), `BETA = 1`
(σ_s, seizure) and `GAMMA = 2` (σ_p, postictal).

## Requirements

Python ≥ 3.11 with

```
numpy>=2.3
scipy>=1.16
joblib>=1.5
matplotlib>=3.10
```

```bash
pip install -r requirements.txt
```

The results in the paper were produced with Python 3.11.14, numpy 2.3.3, scipy 1.16.2,
joblib 1.5.2 and matplotlib 3.10.7.

## Reproducing the paper

```bash
./run_all.sh                    # or PYTHON=/path/to/python ./run_all.sh
```

This runs `run_simulation_study.py` for each network of the paper:

| command | network | paper |
|---|---|---|
| `POTTS_N=10 python3 run_simulation_study.py` | feed-forward, N = 10 | Tables 1 and 2 |
| `POTTS_N=20 python3 run_simulation_study.py` | feed-forward, N = 20 | Figures 1, 2 and B.1; Tables 1 and 2 |
| `POTTS_N=40 python3 run_simulation_study.py` | feed-forward, N = 40 | Figures B.2–B.4; Tables 1 and 2 |
| `POTTS_N=40 POTTS_NET=threenetworks python3 run_simulation_study.py` | three networks, N = 40 | Figures B.5–B.7; Tables 1 and 2 |
| `POTTS_N=40 POTTS_NET=threenetworks POTTS_NSZ=100,200 python3 run_simulation_study.py` | three networks, 100 and 200 seizures | Figure B.8 |

Each run writes to `./results/N<channels>[_<network>]/` (the last one to its subfolder
`seizures_100_200/`):

| output | contents |
|---|---|
| `potts_simulated_seizures.png` | example recordings |
| `network_summary.json` | ground-truth summary (Table 1) |
| `potts_sample_size_results.npz` | coupling error, SOZ identification and edge AUC for every data set (Table 2) |
| `potts_sample_size_maps.png`, `potts_sample_size_error.png`, `potts_sample_size_identification.png` | recovery figures |

The random generators are seeded, so the runs reproduce the paper's numbers (individual
fits can differ in the last digits through floating-point round-off in the optimiser,
which does not change the reported values). The example recordings, the ground-truth
summary and the sample-size study all use the same ground-truth network.

The sample-size study fits 300 models per network (50 data sets for each of six numbers
of seizures) and runs the fits in parallel through joblib. On a laptop the N = 10 study
takes well under a minute; N = 40 and the runs with 100–200 seizures take considerably
longer.

## Point estimate and Bayesian estimates

```bash
./run_all_bayes.sh               # or PYTHON=/path/to/python ./run_all_bayes.sh
```

For each case, `run_bayes_study.py` simulates the seizures once and estimates `W` on the
same data in three ways, all under the same Gaussian prior (mean 0; sd 1/√0.1 ≈ 3.16 on
the couplings between channels and 10 on the diagonal blocks):

| estimator | what it gives |
|---|---|
| point estimate | the maximum a posteriori (ridge) estimate |
| mean-field posterior | a factorised Gaussian: a mean and an sd for every coupling |
| full-covariance posterior | one Gaussian per target channel, with the correlations between its incoming couplings |

| command | case | paper |
|---|---|---|
| `POTTS_N=20 BAYES_NSZ=20,50 python3 run_bayes_study.py` | feed-forward, N = 20, 20 and 50 seizures | Table A.1 |
| `POTTS_N=40 BAYES_NSZ=50 python3 run_bayes_study.py` | feed-forward, N = 40, 50 seizures | Section 5 (Bayesian inversion); Table A.1; Figure A.2 |
| `POTTS_N=40 POTTS_NET=threenetworks BAYES_NSZ=50,100,200 python3 run_bayes_study.py` | three networks, N = 40, 50, 100 and 200 seizures | Section 5 (Bayesian inversion); Table A.1; Figure A.3 (50 seizures) |
| `POTTS_N=40 POTTS_NET=threenetworks BAYES_NSZ=500 python3 run_bayes_study.py` | three networks, N = 40, 500 seizures | Section 5 (Bayesian inversion); Figure 3 |
| `python3 plot_bayes_summary.py` | summary table and figure | Table A.1 |
| `python3 plot_prior_posterior_network.py` | prior and posterior networks | Figure 3 |

Figure A.2 is `results/N40/bayes_sz50/fullcov_state_blocks.png` and Figure A.3 is
`results/N40_threenetworks/bayes_sz50/fullcov_state_blocks.png`. Figure 3 is
`results/prior_posterior_network.png`; its rows are the feed-forward network with 50
seizures and the three networks with 50, 200 and 500 seizures, and rows whose results
are missing are left out.

Additional variables: `BAYES_JOBS` (parallel processes, default all cores) and
`BAYES_METHODS` (a subset of `point,meanfield,fullcov`; the point estimate is computed
with the mean-field fit).

Each case writes to `./results/N<channels>[_<network>]/bayes_sz<n>/`:

| output | contents |
|---|---|
| `bayes_simulated_seizures.png` | the first four recordings |
| `fullcov_state_blocks.png`, `meanfield_state_blocks.png` | true `W`, posterior mean, posterior sd and \|mean\|/sd, by block |
| `fullcov_vs_meanfield.png` | the two posteriors against the truth and each other, and their calibration |
| `fullcov_correlations.png` | posterior correlations of the couplings into an onset channel and a recruited channel |
| `bayes_metrics.json` | all scores, run times and convergence |
| `bayes_results.npz` | data, truth and the three estimates (with the full covariances) |

`plot_bayes_summary.py` writes `results/bayes_summary.txt` (one row per case and
estimator) and `results/bayes_summary_N40.png`.

The scores are computed over the free couplings and split into diagonal blocks, true
edges and non-edges: coverage of the 95% credible intervals and median |z| (0.674 if
calibrated), RMSE, edge AUC (from ‖μ_ij‖ and from the posterior z-score Σ(μ/λ)²), and
whether the two channels with the largest seizure-onset coupling W_ii^{σ_s σ_b} are the
SOZ. The data are simulated from a generator seeded with 2026 + 100 N + n (+1 for the
three-network model), and both posteriors start from the prior, so the runs reproduce
the numbers in Section 5 and Table A.1 of the paper. For example, for N = 20 with 20 seizures the 95%
coverage is 0.73 for the mean-field and 0.95 for the full-covariance posterior.

Note that the point estimate here is not quite the estimate of the sample-size study
above. `run_potts_sample_size.py` removes channels that never leave baseline before
fitting; the Bayesian comparison keeps them, and the posterior leaves their couplings at
the prior.

Run times on a 10-core laptop (mean-field, which includes the point estimate / full
covariance): N = 20 with 20 and 50 seizures, under 1.5 min each; N = 40 feed-forward with
50 seizures, 4 / 6 min; three networks with 50, 100 and 200 seizures, 2–7 / 2–12 min;
three networks with 500 seizures, about 1 h / 2 h. The whole of `run_all_bayes.sh` takes
about 4 hours, most of it for the 500-seizure case.

## Networks

The network is chosen with environment variables:

| variable | values | default |
|---|---|---|
| `POTTS_NET` | `feedforward`, `threenetworks`, `twonetworks`, `reciprocal`, `multifocal` | `feedforward` |
| `POTTS_N` | number of channels | `20` |
| `POTTS_SOZ` | onset channels per network (1 or 2) | `2` |
| `POTTS_NSZ` | numbers of seizures for the sample-size study (`run_simulation_study.py` only) | `1,5,10,20,40,80` |

The paper uses `feedforward` (a single two-channel SOZ, N = 10, 20, 40) and
`threenetworks` (three feed-forward networks of 14, 13 and 13 channels, each with its own
SOZ, joined by one weak cross-link in each direction between every pair). The other
networks are additional options that are not reported in the paper:
- `twonetworks`: two weakly coupled feed-forward networks.
- `reciprocal`: a feed-forward network with feedback edges, including edges into the SOZ.
- `multifocal`: the reciprocal network, with the channels that feed back into the SOZ also able to start seizures.

`python3 run_potts_demo.py` (with the same variables) simulates 20 seizures from a
network, fits `W` once and plots the recovery; it takes a few seconds.

## Using the model on your own data

```python
import seizure_propagation as pm

# seqs: list of integer arrays of shape (n_steps + 1, N), one per recording,
# with states 0 = σ_b (baseline), 1 = σ_s (seizure), 2 = σ_p (postictal)
W, theta, hist = pm.fit(seqs, T=1.0, method="lbfgs", ridge=0.1, ridge_diag=0.01)

p_onset = pm.onset_probability(W, theta)   # P(σ_b → σ_s) of each channel with the network at baseline
```

`W` is returned in the reference gauge. The baseline state σ_b is the reference for both
the source and the target state, and the bias is absorbed into the diagonal blocks.
The diagonal block `W[i, i]` describes the excitability and persistence of channel `i`,
and the off-diagonal block `W[i, j]` describes the drive from channel `j` to channel `i`.
Channels that never leave baseline should be removed before fitting; `pm.silent_channels(seqs)`
finds them.

The Bayesian estimates take the same input:

```python
import bayesian_estimation as be

mf = be.invert_meanfield(seqs, T=1.0, n_jobs=-1)   # mean-field posterior
mf["mu"], mf["lam"]                                 # posterior mean and sd, shape (N, N, 3, 3)
mf["mu_map"]                                        # point (MAP) estimate under the same prior

fc = be.invert_fullcov(seqs, T=1.0, n_jobs=-1)     # full-covariance posterior
fc["mu"], fc["lam"]                                 # posterior mean and marginal sd
fc["Sigma"][i]                                      # covariance of the couplings into channel i
```

The prior is set with `prior=be.prior_arrays(N, ...)`. Couplings that are fixed by the
gauge have sd 0.

## Use of AI tools

Claude (Anthropic) was used as an assistant in writing this code. The code was reviewed
and verified by the author.

## Disclaimer

This code is provided for research purposes only. It is not a medical device, has not
been validated for clinical use, and has not been reviewed or approved by any regulatory
authority. It must not be used to diagnose, treat or make decisions about the care of
any patient, including the localisation of the seizure onset zone or the planning of
epilepsy surgery or neuromodulation. Any clinical decision remains the responsibility
of qualified clinicians using validated methods.

## License

Released under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0);
see [LICENSE](LICENSE). The code may be used, changed and shared for noncommercial
purposes, such as academic research, teaching and personal study. Commercial use is not
permitted; for commercial use, contact the author. The software is provided "as is",
without warranty of any kind.
