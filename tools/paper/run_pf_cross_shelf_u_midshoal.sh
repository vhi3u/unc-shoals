#!/bin/bash
# run_pf_cross_shelf_u_midshoal.sh -- pf_cross_shelf_u with the second transect at mid-shoal (experimental)
#
#   bash tools/paper/run_pf_cross_shelf_u_midshoal.sh [cluster]   (default paper_sweep_main)
#
# The lower line plots at x = shoreface_L + L_S / 2 run by run (30, 25, 20 km for
# L_S = 40, 30, 20 km) instead of x = 50 km. Writes plots/<cluster>/extra/pf_cross_shelf_u_midshoal.png.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_cross_shelf_u_midshoal "pf_cross_shelf_u(${PF_OPTS}, 'x2', 'midshoal');"
