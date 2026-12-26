#!/bin/bash
# run_pf_cross_shelf_u_surface.sh -- pf_cross_shelf_u with the time-mean SURFACE u on the maps
#
#   bash tools/paper/run_pf_cross_shelf_u_surface.sh [cluster]   (default paper_sweep_main)
#
# Writes plots/<cluster>/extra/pf_cross_shelf_u_surface.png (the line plots as in pf_cross_shelf_u).
# The first run adds u_s to each run's cache (reads the top level of u once).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_cross_shelf_u_surface "pf_cross_shelf_u(${PF_OPTS}, 'level', 'surface');"
