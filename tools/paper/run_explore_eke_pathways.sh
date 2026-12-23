#!/bin/bash
# run_explore_eke_pathways.sh -- two-pathway EKE budget (losses, baroclinic efficiency, wind) and the north-strip checks (box-top sensitivity, full-width surface profiles)
#
#   bash tools/paper/run_explore_eke_pathways.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/explore/explore_eke_pathways{,_y}.png ; the tables per run in
# plots/<cluster>/logs/explore_eke_pathways.log (paste that back). From the caches; the first run adds
# the bottom-cell fields to each run's ps_fields cache (reads its windows once more, a few minutes a run).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run explore_eke_pathways "explore_eke_pathways(${PF_OPTS}, 'pdf', false);"
