#!/bin/bash
# run_pf_equilibration.sh -- shelf EKE and Q_off per 5-day window against time for the v0 runs (are they equilibrated?)
#
#   bash tools/paper/run_pf_equilibration.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/pf_equilibration_v0.png ; log plots/<cluster>/logs/pf_equilibration_v0.log.
# Another sweep: edit 'sweep' below ('tau', 'Zs', 'Ls').
# REFRESH=1 bash ... rebuilds the cached gate series (ps_gate) first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_equilibration_v0 "pf_equilibration(${PF_OPTS}, 'sweep', 'v0');"
