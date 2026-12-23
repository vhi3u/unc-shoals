#!/bin/bash
# run_pf_ratio_window.sh -- C_BC / C_BT against the averaging window length
# (windows ending on each run's last day). From the repo root:
#   PF_PDF=0 bash tools/paper/run_pf_ratio_window.sh paper_sweep_main
# PF_RUNS="label1 label2" picks the runs (default the 100-day runs at 500 m and 250 m);
# PF_LENGTHS="10 20 30" the window lengths in days (default 10 to 80 by 10).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
runs=""; for l in ${PF_RUNS:-}; do runs="${runs:+$runs, }'$l'"; done
[ -n "$runs" ] && PF_OPTS="${PF_OPTS}, 'runs', {${runs}}"
[ -n "${PF_LENGTHS:-}" ] && PF_OPTS="${PF_OPTS}, 'lengths', [${PF_LENGTHS}]"
pf_run pf_ratio_window "pf_ratio_window(${PF_OPTS});"
