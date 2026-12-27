#!/bin/bash
# run_pf_cross_shelf_u_midshoal.sh -- pf_cross_shelf_u with the second transect on the shoal (experimental)
#
#   bash tools/paper/run_pf_cross_shelf_u_midshoal.sh [cluster]   (default paper_sweep_main)
#
# The lower line plots at mid-shoal, x_r + L_S/2 (x_r = 5 km, the ramp's centre:
# 25, 20, 15 km for L_S = 40, 30, 20), run by run; the paper's pf_cross_shelf_u has
# them at the shoal's end, x_r + L_S. Writes plots/<cluster>/extra/pf_cross_shelf_u_midshoal.png.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_cross_shelf_u_midshoal "pf_cross_shelf_u(${PF_OPTS}, 'x2', 'midshoal');"
