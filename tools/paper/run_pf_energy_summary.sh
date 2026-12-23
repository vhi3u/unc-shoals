#!/bin/bash
# run_pf_energy_summary.sh -- shelf-mean C_BC and C_BT against each swept parameter (2 x 2, as pf_transport_eke)
#
#   bash tools/paper/run_pf_energy_summary.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_energy_summary.png ; log plots/<cluster>/logs/pf_energy_summary.log (the values of every run).
# Runs on its own: fix tools/paper/pf_energy_summary.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_energy_summary "pf_energy_summary(${PF_OPTS});"
