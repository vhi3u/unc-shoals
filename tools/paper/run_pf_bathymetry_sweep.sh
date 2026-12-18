#!/bin/bash
# run_pf_bathymetry_sweep.sh -- the shelf_ref sweep's bathymetry: the 3-D reference and the Z_s and L_s sections (needs no model output)
#
#   bash tools/paper/run_pf_bathymetry_sweep.sh [cluster]      (default shelf_ref)
#
# Writes plots/<cluster>/pf_bathymetry_sweep.{png,pdf}; log plots/<cluster>/logs/pf_bathymetry_sweep.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-shelf_ref}" || exit 1
pf_run pf_bathymetry_sweep "pf_bathymetry_sweep(${PF_OPTS});"
