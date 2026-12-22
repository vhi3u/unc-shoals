#!/bin/bash
# run_pf_transport_res.sh -- the cross-shelf transport at x = 60 km against y,
# one panel per run (default the shelf_ref reference at 250 m and 500 m).
# From the repo root:
#   PF_PDF=0 bash tools/paper/run_pf_transport_res.sh shelf_ref
# PF_RUNS="label1 label2" picks the runs; PF_XLINE=<km> the line; PF_SPAN as for the other figures.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-shelf_ref}" || exit 1
runs=""; for l in ${PF_RUNS:-}; do runs="${runs:+$runs, }'$l'"; done
[ -n "$runs" ] && PF_OPTS="${PF_OPTS}, 'runs', {${runs}}"
[ -n "${PF_XLINE:-}" ] && PF_OPTS="${PF_OPTS}, 'x_line', ${PF_XLINE}"
pf_run pf_transport_res "pf_transport_res(${PF_OPTS});"
