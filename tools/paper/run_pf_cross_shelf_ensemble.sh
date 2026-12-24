#!/bin/bash
# run_pf_cross_shelf_ensemble.sh -- the Z_S and L_S sweeps: int u dz against y at x = 40, 50, 60 km overlaid
#
#   bash tools/paper/run_pf_cross_shelf_ensemble.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_cross_shelf_ensemble.png ; log plots/<cluster>/logs/pf_cross_shelf_ensemble.log.
# Runs on its own: fix tools/paper/pf_cross_shelf_ensemble.m and rerun just this script.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_cross_shelf_ensemble "pf_cross_shelf_ensemble(${PF_OPTS});"
