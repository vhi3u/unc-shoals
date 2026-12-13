#!/bin/bash
# run_pf_transport_dye.sh -- cross-shore volume and shelf-water (dye) transport against each swept parameter (Zhao et al.)
#
#   bash tools/paper/run_pf_transport_dye.sh [cluster]     (default paper_sweep; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_transport_dye.{png,pdf}; log plots/<cluster>/logs/pf_transport_dye.log
# (the per-run fluxes are printed there). Needs the cape_dye gate files (cape_shelf.nc).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep}" || exit 1
pf_run pf_transport_dye "pf_transport_dye(${PF_OPTS});"
