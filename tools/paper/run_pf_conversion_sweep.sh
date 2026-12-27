#!/bin/bash
# run_pf_conversion_sweep.sh -- C_BC and C_BT overlaid, 2 x 6 maps: Z_s, L_s; v0, no wind, upwelling, downwelling
#
#   bash tools/paper/run_pf_conversion_sweep.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/pf_conversion_sweep.png and pf_conversion_sweep_fraction.png ; log plots/<cluster>/logs/pf_conversion_sweep.log.
# Runs on its own: fix tools/paper/pf_conversion_sweep.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_conversion_sweep "pf_conversion_sweep(${PF_OPTS}); pf_conversion_sweep(${PF_OPTS}, 'view', 'fraction');"
