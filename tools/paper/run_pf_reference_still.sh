#!/bin/bash
# run_pf_reference_still.sh -- vishoals_still of the reference run PS_R, last snapshot
#
#   bash tools/paper/run_pf_reference_still.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_reference_still.png ; log plots/<cluster>/logs/pf_reference_still.log.
# Runs on its own: fix tools/paper/pf_reference_still.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_reference_still "pf_reference_still(${PF_OPTS});"
