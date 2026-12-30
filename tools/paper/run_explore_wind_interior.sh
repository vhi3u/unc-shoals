#!/bin/bash
# run_explore_wind_interior.sh -- does the interior carry the wind's drag-balanced current, or only the
# forced boundaries? Depth-mean v (last 30 days, y0 + 20 km to the north strip - 20 km) against the wind_exterior current, for
# the wind sweep (paper_unified: every run has the east wall); in paper_sweep_main the runs with east_bc set
# (the east-boundary tests 26-33) and its Wp02, Wm02.
#
#   bash tools/paper/run_explore_wind_interior.sh [cluster]       (default paper_unified; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/explore_wind_interior.png ; the box means in plots/<cluster>/logs/explore_wind_interior.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_unified}" || exit 1
pf_run explore_wind_interior "explore_wind_interior(${PF_OPTS});"
