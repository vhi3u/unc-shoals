#!/bin/bash
# run_pf_qoff_eddy.sh -- offshore export split into mean-flow and eddy parts for the v0 runs
#
#   bash tools/paper/run_pf_qoff_eddy.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/pf_qoff_eddy_v0.png ; log plots/<cluster>/logs/pf_qoff_eddy_v0.log.
# Another sweep: edit 'sweep' below ('tau', 'Zs', 'Ls').
# REFRESH=1 bash ... rebuilds the cached gate series (ps_gate) first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_qoff_eddy_v0 "pf_qoff_eddy(${PF_OPTS}, 'sweep', 'v0');"
