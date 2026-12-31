#!/bin/bash
# run_pf_vorticity_condensed.sh -- surface vorticity (zeta / f): no wind, downwelling and upwelling at |tau| = 0.01 (at 0.02 the downwelling front is unstable without the shoal: bare-shelf run 15)
#
#   bash tools/paper/run_pf_vorticity_condensed.sh [cluster]       (default paper_unified; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_vorticity_condensed.{png,pdf} ; log plots/<cluster>/logs/pf_vorticity_condensed.log.
# Runs on its own: fix tools/paper/pf_vorticity_wind.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_unified}" || exit 1
pf_run pf_vorticity_condensed "pf_vorticity_wind(${PF_OPTS}, 'sign', 'pair', 'tau', 0.01);"
