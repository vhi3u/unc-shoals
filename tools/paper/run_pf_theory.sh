#!/bin/bash
# run_pf_theory.sh -- model against theory: geometric steering, wind-driven export, wind regime
#
#   bash tools/paper/run_pf_theory.sh [cluster]       (default paper_sweep; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_theory.{png,pdf,csv} ; log plots/<cluster>/logs/pf_theory.log.
# Runs on its own: fix tools/paper/pf_theory.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep}" || exit 1
pf_run pf_theory "pf_theory(${PF_OPTS});"
