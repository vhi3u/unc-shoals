#!/bin/bash
# run_pf_pv_3d.sh -- the reference run's time-mean potential vorticity in 3-D: Ertel PV, and its vertical part alone
#
#   bash tools/paper/run_pf_pv_3d.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_pv_3d.png (Ertel PV) and pf_pv_3d_vertical.png ((f + zeta) b_z) ;
# log plots/<cluster>/logs/pf_pv_3d.log (the scale, the shares of the shelf water in each surface and with f q < 0).
# Runs on its own: fix tools/paper/pf_pv_3d.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_pv_3d "pf_pv_3d(${PF_OPTS}); pf_pv_3d(${PF_OPTS}, 'pv', 'vertical');"
