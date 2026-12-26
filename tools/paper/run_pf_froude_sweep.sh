#!/bin/bash
# run_pf_froude_sweep.sh -- densimetric Froude number maps, Z_s and L_s sweeps
#
#   bash tools/paper/run_pf_froude_sweep.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/pf_froude_sweep.png ; log plots/<cluster>/logs/pf_froude_sweep.log.
# Runs on its own: fix tools/paper/pf_froude_sweep.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_froude_sweep "pf_froude_sweep(${PF_OPTS});"
