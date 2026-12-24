#!/bin/bash
# run_pf_temperature_upwelling.sh -- surface temperature, upwelling-favourable winds
#
#   bash tools/paper/run_pf_temperature_upwelling.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_temperature_upwelling.{png,pdf} ; log plots/<cluster>/logs/pf_temperature_upwelling.log.
# Runs on its own: fix tools/paper/pf_vorticity_wind.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_temperature_upwelling "pf_vorticity_wind(${PF_OPTS}, 'sign', 'up', 'field', 'T');"
