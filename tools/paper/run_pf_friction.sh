#!/bin/bash
# run_pf_friction.sh -- bottom friction: Q_s, the leak against C_d u_b^2 L_s / f, u_b, EKE
#
#   bash tools/paper/run_pf_friction.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_friction.{png,pdf} ; log plots/<cluster>/logs/pf_friction.log.
# Runs on its own: fix tools/paper/pf_friction.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_friction "pf_friction(${PF_OPTS});"
