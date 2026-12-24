#!/bin/bash
# run_pf_conversion_overlap.sh -- where C_BC (red) and C_BT (blue) feed the eddies in the reference run: the water column in 3-D, and a plan view
#
#   bash tools/paper/run_pf_conversion_overlap.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_conversion_overlap.png (the whole water column, 3-D) and pf_conversion_overlap_2d.png (depth integrated, plan view) ;
# log plots/<cluster>/logs/pf_conversion_overlap.log (the shares of the shelf where each, and both, feed the eddies).
# Runs on its own: fix tools/paper/pf_conversion_overlap.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_conversion_overlap "pf_conversion_overlap(${PF_OPTS}); pf_conversion_overlap(${PF_OPTS}, 'view', '2d');"
