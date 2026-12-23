#!/bin/bash
# run_pf_upwelling.sh -- surface T anomaly and w over the cape and shoal (upwelled bottom water)
#
#   bash tools/paper/run_pf_upwelling.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_upwelling.{png,pdf} ; log plots/<cluster>/logs/pf_upwelling.log.
# Runs on its own: fix tools/paper/pf_upwelling.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_upwelling "pf_upwelling(${PF_OPTS});"
