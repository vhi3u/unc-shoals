#!/bin/bash
# run_pf_sections_energy_sweeps.sh -- pf_sections_energy for the v0, Z_s and L_s sweeps
#
#   bash tools/paper/run_pf_sections_energy_sweeps.sh [cluster]   (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/extra/pf_sections_energy_{v0,Zs,Ls}.png ; log plots/<cluster>/logs/pf_sections_energy_sweeps.log.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_sections_energy_sweeps "pf_sections_energy(${PF_OPTS}, 'sweep', 'v0'); pf_sections_energy(${PF_OPTS}, 'sweep', 'Zs'); pf_sections_energy(${PF_OPTS}, 'sweep', 'Ls');"
