#!/bin/bash
# run_pf_cross_shelf_u.sh -- time-mean cross-shelf velocity for the Z_s, L_s, Z_sh sweeps, and transport against y at the shelf break
#
#   bash tools/paper/run_pf_cross_shelf_u.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_cross_shelf_u.{png,pdf} ; log plots/<cluster>/logs/pf_cross_shelf_u.log.
# Runs on its own: fix tools/paper/pf_cross_shelf_u.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_cross_shelf_u "pf_cross_shelf_u(${PF_OPTS});"
