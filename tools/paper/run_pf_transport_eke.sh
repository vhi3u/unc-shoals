#!/bin/bash
# run_pf_transport_eke.sh -- Q_s, Q_sb and shelf EKE against every swept parameter
#
#   bash tools/paper/run_pf_transport_eke.sh [cluster]       (default paper_sweep_main; Derecho/Casper login node)
#
# Writes plots/<cluster>/pf_transport_eke.{png,pdf,csv} ; log plots/<cluster>/logs/pf_transport_eke.log.
# Runs on its own: fix tools/paper/pf_transport_eke.m and rerun just this script.
# REFRESH=1 bash ... rebuilds the cached run fields first.
source "$(dirname "${BASH_SOURCE[0]}")/paper_env.sh" "${1:-paper_sweep_main}" || exit 1
pf_run pf_transport_eke "pf_transport_eke(${PF_OPTS});"
