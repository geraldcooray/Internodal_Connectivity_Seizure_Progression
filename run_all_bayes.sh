#!/usr/bin/env bash
# Point estimate, mean-field and full-covariance posteriors on the simulated data of the
# paper (Section 5, Appendix A). Results go to ./results/<network>/bayes_sz<n>/ and ./results/bayes_summary*.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}

POTTS_N=20 BAYES_NSZ=20,50 $PY run_bayes_study.py                         # feed-forward, N = 20
POTTS_N=40 BAYES_NSZ=50    $PY run_bayes_study.py                         # feed-forward, N = 40
POTTS_N=40 POTTS_NET=threenetworks BAYES_NSZ=50,100,200 $PY run_bayes_study.py  # three networks, N = 40
POTTS_N=40 POTTS_NET=threenetworks BAYES_NSZ=500 $PY run_bayes_study.py  # 500 seizures, about 3 hours
$PY plot_bayes_summary.py                                                 # summary table and figure
$PY plot_prior_posterior_network.py                                       # Figure 3
