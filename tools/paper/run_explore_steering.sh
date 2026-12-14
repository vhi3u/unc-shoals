#!/bin/bash
# run_explore_steering.sh -- round 3: eps laws for the steering crossing point, and the shelf-break chain with the best one
#
#   bash tools/paper/run_explore_steering.sh [cluster]   (default paper_sweep; Derecho/Casper login node)
#
# From the caches (ps_theory, ps_fields, steering_test CSVs). Not in the paper suite.
# Writes plots/<cluster>/explore/explore3.png; log plots/<cluster>/logs/explore_steering.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep}" || exit 1
pf_run explore_steering "explore_steering(${PF_OPTS}, 'pdf', false);"
