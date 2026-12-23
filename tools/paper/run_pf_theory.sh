#!/bin/bash
# run_pf_theory.sh -- model against theory (Zhao et al.): EKE, flank-gate Q_s, shelf-break Q_sb,off
#
#   bash tools/paper/run_pf_theory.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_theory{,_measured,_eq8,_shear}.{png,pdf} with the
# shelf-mean EKE, and the same with _wake (the wake-box EKE); log
# plots/<cluster>/logs/pf_theory.log (fits, transport budget, C_BT / C_BC).
# The first call computes ps_theory (APE, steering, conversions: slow) and caches it.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_theory "pf_theory(${PF_OPTS}); pf_theory(${PF_OPTS}, 'eke', 'wake');"
