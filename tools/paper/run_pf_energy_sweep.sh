#!/bin/bash
# run_pf_energy_sweep.sh -- energy reservoirs and conversions across the Z_s and L_s sweeps (maps, conversions against x)
#
#   bash tools/paper/run_pf_energy_sweep.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_energy_sweep_<q>.png for q = EKE MKE MAPE EAPE CBT CBC ; log plots/<cluster>/logs/pf_energy_sweep.log.
# Runs on its own: fix tools/paper/pf_energy_sweep.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_energy_sweep "pf_energy_sweep(${PF_OPTS});"
