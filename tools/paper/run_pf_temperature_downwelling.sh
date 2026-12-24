#!/bin/bash
# run_pf_temperature_downwelling.sh -- surface temperature, downwelling-favourable winds
#
#   bash tools/paper/run_pf_temperature_downwelling.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_temperature_downwelling.{png,pdf} ; log plots/<cluster>/logs/pf_temperature_downwelling.log.
# Runs on its own: fix tools/paper/pf_vorticity_wind.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_temperature_downwelling "pf_vorticity_wind(${PF_OPTS}, 'sign', 'down', 'field', 'T');"
