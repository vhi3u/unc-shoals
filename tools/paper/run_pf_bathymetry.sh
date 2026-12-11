#!/bin/bash
# run_pf_bathymetry.sh -- the idealized bathymetry; Z_s, L_s, Z_sh and the gates (needs no model output)
#
#   bash tools/paper/run_pf_bathymetry.sh [cluster]       (default paper_sweep; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_bathymetry.{png,pdf} ; log plots/<cluster>/logs/pf_bathymetry.log.
# Runs on its own: fix tools/paper/pf_bathymetry.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep}" || exit 1
pf_run pf_bathymetry "pf_bathymetry(${PF_OPTS});"
