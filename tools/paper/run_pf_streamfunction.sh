#!/bin/bash
# run_pf_streamfunction.sh -- PS_R and PS_cape: recirculation and overturning streamfunctions (time mean)
#
#   bash tools/paper/run_pf_streamfunction.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Days 50-100 of the reference (its 100-day run), set in pf_streamfunction.m.
# Writes plots/<cluster>/pf_streamfunction.png (the whole shelf's overturning) and
# pf_streamfunction_shoal.png (over the shoal band y0 +- 5 km) ; log plots/<cluster>/logs/pf_streamfunction.log.
# Runs on its own: fix tools/paper/pf_streamfunction.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_streamfunction "pf_streamfunction(${PF_OPTS}); pf_streamfunction(${PF_OPTS}, 'band', 'shoal');"
