#!/bin/bash
# run_pf_energy_maps.sh -- plan-view maps of MKE, EKE, MAPE, EAPE and of C_BT, C_BC
#
#   bash tools/paper/run_pf_energy_maps.sh [cluster]     (default paper_sweep; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_energy_maps.{png,pdf} and pf_conversion_maps.{png,pdf};
# log plots/<cluster>/logs/pf_energy_maps.log (with the shelf means per run).
# Paper sweeps: PS_R, PS_cape, PS_Wp02, PS_Wm02; other clusters: every run.
# REFRESH=1 bash ... rebuilds the cached maps; PF_SPAN="45 50" averages days 45-50.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep}" || exit 1
pf_run pf_energy_maps "pf_energy_maps(${PF_OPTS});"
