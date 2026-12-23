#!/bin/bash
# run_pf_scalings.sh -- the scalings that work: flank Q_s vs Q_s,pred; shelf-break share vs gap/Ld; C_BC vs C_BT; EKE flushing balance
#
#   bash tools/paper/run_pf_scalings.sh [cluster]     (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_scaling_transport, pf_scaling_energy and
# pf_scaling_energy_wake .{png,pdf}; log plots/<cluster>/logs/pf_scalings.log
# (the exp fit, the flushing constant, per-run tables). Reads the ps_theory cache
# (run_pf_theory.sh builds it; otherwise the first call builds it: slow).
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_scalings "pf_scalings(${PF_OPTS}); pf_scalings(${PF_OPTS}, 'eke', 'wake');"
