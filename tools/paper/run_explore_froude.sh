#!/bin/bash
# run_explore_froude.sh -- the densimetric Froude number of the reference run: where the flow is critical
#
#   bash tools/paper/run_explore_froude.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Maps of the mode-1 internal wave speed c1 = (1/pi) int N dz and Fr = |u| / c1 for the
# time-mean flow and for the rms speed (mean + eddies), Fr = 1 contoured. Not in run_paper_figs.
# Writes plots/<cluster>/explore_froude.png ; log plots/<cluster>/logs/explore_froude.log
# (median c1 and the share of the shelf with Fr > 1). Another run: edit the call to add 'run', '<label>'.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run explore_froude "explore_froude(${PF_OPTS});"
