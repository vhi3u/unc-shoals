#!/bin/bash
# run_explore_form_drag.sh -- the form-drag diagnostics D1-D6 of the form-drag literature note (Klymak et al. 2021,
# Warner & MacCready 2014, Jagannathan et al. 2021) on the paper runs: pressure rebuilt from the time-mean momentum
# balance, topographic form drag on the shoal against the hybrid law, the alongshore momentum budget, the energy
# share reaching the eddies, and the depth-integrated vorticity sources
#
#   bash tools/paper/run_explore_form_drag.sh [cluster] [halfwidth_km]   (defaults paper_sweep_main, 25; Derecho/Casper)
#
# A halfwidth other than 25 km names the log and figure explore_form_drag_hw<km>.
# Writes plots/<cluster>/extra/explore_form_drag.png and the tables in
# plots/<cluster>/logs/explore_form_drag.log (paste that back). Caches formdrag_<label>.mat per run.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
HW="${2:-25}"; NM=explore_form_drag; [ "$HW" != 25 ] && NM="explore_form_drag_hw${HW}"
pf_run "$NM" "explore_form_drag(${PF_OPTS}, 'halfwidth', ${HW}, 'pdf', false);"
