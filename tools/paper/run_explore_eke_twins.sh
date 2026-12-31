#!/bin/bash
# run_explore_eke_twins.sh -- depth-mean EKE of each shoal run against its bare-shelf twin (paper_unified: the
# reference and Wm02, Wp02, Wp03 with runs 14-17): maps of shoal, bare, shoal - bare, and box means (shelf /
# offshore, upstream / downstream of the shoal) and the EKE-weighted mean x in the log
#
#   bash tools/paper/run_explore_eke_twins.sh [cluster]       (default paper_unified; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/explore_eke_twins.png ; the log plots/<cluster>/logs/explore_eke_twins.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_unified}" || exit 1
pf_run explore_eke_twins "explore_eke_twins(${PF_OPTS});"
