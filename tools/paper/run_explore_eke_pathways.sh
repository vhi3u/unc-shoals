#!/bin/bash
# run_explore_eke_pathways.sh -- two-pathway EKE budget: loss rate, baroclinic and barotropic closures, wind input
#
#   bash tools/paper/run_explore_eke_pathways.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/explore/explore_eke_pathways.png ; the tables per run in
# plots/<cluster>/logs/explore_eke_pathways.log (paste that back). From the caches only.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run explore_eke_pathways "explore_eke_pathways(${PF_OPTS}, 'pdf', false);"
