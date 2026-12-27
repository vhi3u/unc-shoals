#!/bin/bash
# run_pf_cross_shelf_u_midshoal.sh -- pf_cross_shelf_u with the second transect on the shoal (experimental)
#
#   bash tools/paper/run_pf_cross_shelf_u_midshoal.sh [cluster]   (default paper_sweep_main)
#
# The lower line plots run by run instead of at x = 50 km, from the ramp's centre
# x0 = 5 km where L_S starts: mid-shoal x0 + L_S/2 (25, 20, 15 km for L_S = 40, 30, 20)
# and the shoal's end x0 + L_S (45, 35, 25 km).
# Writes plots/<cluster>/extra/pf_cross_shelf_u_midshoal.png and pf_cross_shelf_u_shoalend.png.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_cross_shelf_u_midshoal "pf_cross_shelf_u(${PF_OPTS}, 'x2', 'midshoal'); pf_cross_shelf_u(${PF_OPTS}, 'x2', 'shoalend');"
