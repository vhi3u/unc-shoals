#!/bin/bash
# run_explore_wind_interior.sh -- does the interior carry the wind's drag-balanced current, or only the
# forced boundaries? Depth-mean v (last 30 days, y 70-110 km) against the wind_exterior current, for
# the east-boundary tests (runs 26-29) and the paper's Wp02, Wm02.
#
#   bash tools/paper/run_explore_wind_interior.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/explore_wind_interior.png ; the box means in plots/<cluster>/logs/explore_wind_interior.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run explore_wind_interior "explore_wind_interior(${PF_OPTS});"
