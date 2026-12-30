#!/bin/bash
# run_pf_bathymetry_sweep.sh -- the paper sweep's bathymetry: the 3-D reference and the Z_s and L_s sections (needs no model output)
#
#   bash tools/paper/run_pf_bathymetry_sweep.sh [cluster]      (default paper_unified)
#
# Writes plots/<cluster>/pf_bathymetry_sweep.{png,pdf}; log plots/<cluster>/logs/pf_bathymetry_sweep.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_unified}" || exit 1
pf_run pf_bathymetry_sweep "pf_bathymetry_sweep(${PF_OPTS});"
