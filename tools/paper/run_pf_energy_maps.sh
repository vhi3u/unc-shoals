#!/bin/bash
# run_pf_energy_maps.sh -- plan-view maps of MKE, EKE, MAPE, EAPE and of C_BT, C_BC
#
#   bash tools/paper/run_pf_energy_maps.sh [cluster]     (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_energy_maps_<cluster>.{png,pdf} and pf_conversion_maps_<cluster>.{png,pdf}
# (with _days<from>-<to> added under PF_SPAN);
# log plots/<cluster>/logs/pf_energy_maps.log (with the shelf means per run).
# Paper sweeps: PS_R, PS_cape, PS_Wp02, PS_Wm02; other clusters: every run.
# REFRESH=1 bash ... rebuilds the cached maps; PF_SPAN="45 50" averages days 45-50.
# PF_RUNS="label1 label2" draws only those runs.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
runs=""; for l in ${PF_RUNS:-}; do runs="${runs:+$runs, }'$l'"; done
[ -n "$runs" ] && PF_OPTS="${PF_OPTS}, 'runs', {${runs}}"
pf_run pf_energy_maps "pf_energy_maps(${PF_OPTS});"
