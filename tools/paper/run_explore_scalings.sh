#!/bin/bash
# run_explore_scalings.sh -- try scaling variants (shelf-break share, steering under wind, EKE) from the caches
#
#   bash tools/paper/run_explore_scalings.sh [cluster]   (default paper_sweep; Derecho/Casper login node)
#
# Needs the ps_theory cache (run_pf_theory.sh). Not in the paper suite. Writes
# plots/<cluster>/explore/explore_scalings{,_wake}.png and the log
# plots/<cluster>/logs/explore_scalings.log (paste that back).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep}" || exit 1
pf_run explore_scalings "explore_scalings(${PF_OPTS}, 'pdf', false); explore_scalings(${PF_OPTS}, 'pdf', false, 'eke', 'wake');"
