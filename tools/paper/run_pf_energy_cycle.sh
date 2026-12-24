#!/bin/bash
# run_pf_energy_cycle.sh -- the shelf's Lorenz energy cycle: no wind, downwelling and upwelling at |tau| = 0.02
#
#   bash tools/paper/run_pf_energy_cycle.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_energy_cycle.png ; log plots/<cluster>/logs/pf_energy_cycle.log (the values of every run).
# Runs on its own: fix tools/paper/pf_energy_cycle.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_energy_cycle "pf_energy_cycle(${PF_OPTS});"
