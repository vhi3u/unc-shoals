#!/bin/bash
# run_pf_plan_view.sh -- plan view of the reference bottom with the gates (spare; needs no model output)
#
#   bash tools/paper/run_pf_plan_view.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_plan_view.{png,pdf} ; log plots/<cluster>/logs/pf_plan_view.log.
# Runs on its own: fix tools/paper/pf_plan_view.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_plan_view "pf_plan_view(${PF_OPTS});"
