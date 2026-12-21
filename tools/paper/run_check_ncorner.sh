#!/bin/bash
# run_check_ncorner.sh -- the offshore north corner: when, where and at what depth
# the C_BC there appears, and the flow through the open ends (log only)
#
#   PF_RUNS="label1 label2" bash tools/paper/run_check_ncorner.sh [cluster]   (default shelf_ref)
#
# Log plots/<cluster>/logs/check_ncorner.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-shelf_ref}" || exit 1
runs=""; for l in ${PF_RUNS:-}; do runs="${runs:+$runs, }'$l'"; done
[ -n "$runs" ] && PF_OPTS="${PF_OPTS}, 'runs', {${runs}}"
pf_run check_ncorner "check_ncorner(${PF_OPTS});"
