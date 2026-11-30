#!/bin/bash
# run_eke_pv.sh — last-window EKE and mean-flow Ertel PV at mid-shelf depth,
# one column per run (tools/plot_eke_pv.jl), on Derecho or Casper.
#
# Usage:
#   ./run_eke_pv.sh                                   # the four DSE runs
#   ./run_eke_pv.sh DSE_v0075_shoal DSE_v0075_cape
#   PLOT_Z=-4 N_WINDOWS=3 ./run_eke_pv.sh ...         # near-surface, last 30 days
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
command -v julia >/dev/null 2>&1 || module load ncarenv/24.12 julia/1.11.2
julia --project="${ROOT}" "${ROOT}/tools/plot_eke_pv.jl" "$@"
