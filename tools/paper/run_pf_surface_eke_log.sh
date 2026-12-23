#!/bin/bash
# run_pf_surface_eke_log.sh -- surface EKE for the Z_s, L_s, Z_sh sweeps, log scale
#
#   bash tools/paper/run_pf_surface_eke_log.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_surface_eke_log.{png,pdf} ; log plots/<cluster>/logs/pf_surface_eke_log.log.
# Runs on its own: fix tools/paper/pf_surface_eke.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_surface_eke_log "pf_surface_eke(${PF_OPTS}, 'scale', 'log');"
