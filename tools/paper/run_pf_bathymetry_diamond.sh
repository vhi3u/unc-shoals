#!/bin/bash
# run_pf_bathymetry_diamond.sh -- the model bottom against GEBCO's Diamond Shoals, SI (needs no model output, but the GEBCO_01_Dec_2026 tile)
#
#   bash tools/paper/run_pf_bathymetry_diamond.sh [cluster]      (default paper_sweep_main)
#
# Writes plots/<cluster>/pf_bathymetry_diamond.png; log plots/<cluster>/logs/pf_bathymetry_diamond.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_bathymetry_diamond "pf_bathymetry_diamond(${PF_OPTS});"
