#!/bin/bash
# run_check_tmax.sh -- does surface T overshoot the initial range? (log only)
#
#   bash tools/paper/run_check_tmax.sh [cluster] ["'runs', {'A','B'}"]
#
# Log plots/<cluster>/logs/check_tmax.log. Default: every run of the cluster's table.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep2}" || exit 1
extra="${2:+, $2}"
pf_run check_tmax "check_tmax(${PF_OPTS}${extra});"
