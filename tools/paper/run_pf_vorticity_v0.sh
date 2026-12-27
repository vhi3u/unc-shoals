#!/bin/bash
# run_pf_vorticity_v0.sh -- surface vorticity (zeta / f): the inflow sweep v0 = 0.1, 0.15, 0.2 m/s (no wind)
#
#   bash tools/paper/run_pf_vorticity_v0.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_vorticity_v0.{png,pdf} ; log plots/<cluster>/logs/pf_vorticity_v0.log.
# Runs on its own: fix tools/paper/pf_vorticity_wind.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_vorticity_v0 "pf_vorticity_wind(${PF_OPTS}, 'sign', 'v0');"
