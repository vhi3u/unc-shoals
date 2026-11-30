#!/bin/bash
# run_offshore_eke.sh — offshore vs wake EKE time series and the cross-shore
# EKE profile (tools/offshore_eke.jl), on Derecho or Casper.
#
# Usage:
#   ./run_offshore_eke.sh                          # the four DSE runs
#   ./run_offshore_eke.sh DSE_v0050_shoal DSE_v0050_cape DSV_v0050_shoal DSV_v0050_cape
#   OFFSHORE_X="60,78" ./run_offshore_eke.sh ...   # move the offshore box (km)
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
command -v julia >/dev/null 2>&1 || module load ncarenv/24.12 julia/1.11.2
julia --project="${ROOT}" "${ROOT}/tools/offshore_eke.jl" "$@"
