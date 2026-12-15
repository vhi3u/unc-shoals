#!/bin/bash
# run_pf_bathymetry_main.sh -- the reference bottom against GEBCO (real Diamond Shoals) and shoal_ref
#
#   bash tools/paper/run_pf_bathymetry_main.sh [cluster]    (default paper_main; needs no model output)
#
# Needs the GEBCO NetCDFs in the repo root (not in git): run it on the laptop.
# Writes plots/<cluster>/pf_bathymetry_main.{png,pdf}; log plots/<cluster>/logs/pf_bathymetry_main.log.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_main}" || exit 1
pf_run pf_bathymetry_main "pf_bathymetry_main(${PF_OPTS});"
