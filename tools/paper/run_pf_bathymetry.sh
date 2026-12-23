#!/bin/bash
# run_pf_bathymetry.sh -- the reference bathymetry: 3-D and the shoal-axis section (needs no model output)
#
#   bash tools/paper/run_pf_bathymetry.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_bathymetry.{png,pdf} ; log plots/<cluster>/logs/pf_bathymetry.log.
# Runs on its own: fix tools/paper/pf_bathymetry.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_bathymetry "pf_bathymetry(${PF_OPTS});"
