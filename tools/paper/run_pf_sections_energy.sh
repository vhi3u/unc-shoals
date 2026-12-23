#!/bin/bash
# run_pf_sections_energy.sh -- band-mean v and sigma_0 sections, and C_BT, C_BC against x (Zhao et al. Fig. 9)
#
#   bash tools/paper/run_pf_sections_energy.sh [cluster]   (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_sections_energy.{png,pdf}; log plots/<cluster>/logs/pf_sections_energy.log.
# The first call reads each run's 3-D windows (cached in paper_cache/.../energy_<run>_y60-140.mat).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_sections_energy "pf_sections_energy(${PF_OPTS});"
