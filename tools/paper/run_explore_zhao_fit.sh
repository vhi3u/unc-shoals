#!/bin/bash
# run_explore_zhao_fit.sh -- Zhao et al.'s EKE theory (Eqs. 5, 7, 8) with their per-wind-regime constant fitting, on our runs
#
#   bash tools/paper/run_explore_zhao_fit.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/explore/explore_zhao_fit.png and the tables in
# plots/<cluster>/logs/explore_zhao_fit.log (paste that back). From ps_theory's cache (theory.mat);
# if it is not there, ps_theory builds it first (ape_wedge and steering_test, slow).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run explore_zhao_fit "explore_zhao_fit(${PF_OPTS}, 'pdf', false);"
