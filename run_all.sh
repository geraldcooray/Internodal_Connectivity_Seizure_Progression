#!/usr/bin/env bash
# Reproduces all simulation results of the paper. Results go to ./results/.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}

POTTS_N=10                       $PY run_simulation_study.py   # Tables 1 and 2
POTTS_N=20                       $PY run_simulation_study.py   # Figures 1, 2, A.1; Tables 1 and 2
POTTS_N=40                       $PY run_simulation_study.py   # Figures A.2-A.4; Tables 1 and 2
POTTS_N=40 POTTS_NET=threenetworks $PY run_simulation_study.py # Figures A.5-A.7; Tables 1 and 2
POTTS_N=40 POTTS_NET=threenetworks POTTS_NSZ=100,200 \
                                 $PY run_simulation_study.py   # Figure A.8 (100 and 200 seizures)
