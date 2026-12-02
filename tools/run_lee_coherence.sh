#!/bin/bash
# run_lee_coherence.sh -- coherent vortices or streaks in the shoal's lee?
#
# From the surface slices in the lee: rotation dominance Q (+1 vortices, 0
# streaks), vortex-core share, elongation and bearing of the vorticity
# structures, slow vs near-inertial EKE, and the eddies' spin against the
# mean flow's strain, per run. See tools/lee_coherence.m.
#
# Usage:
#   ./run_lee_coherence.sh                                  the weak-wind cluster + its unforced reference
#   ./run_lee_coherence.sh CLUSTER [CLUSTER/LABEL ...]      any clusters and single runs
#
#   ./run_lee_coherence.sh cluster_weakwind250_120 cluster_res250_120/R250_Zs05
#
# Reads top_*.nc (6-hourly surface slices), time_avg_3d_*.nc (for the current's
# direction) and sweep_metadata_*.nc under the sweep_output root; needs no rerun.
# Prints a table and writes plots/lee_coherence_*.png and lee_coherence_maps_*.png.
# Extra MATLAB options: set OPTS, e.g. OPTS="'days', 20" ./run_lee_coherence.sh

set -u
[ "$#" -ge 1 ] || set -- cluster_weakwind250_120 cluster_res250_120/R250_Zs05

source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
cd "$(dirname "$0")"

LIST=""
for r in "$@"; do LIST="${LIST}'${r}', "; done
LIST="{${LIST%, }}"
EXTRA="${OPTS:+, ${OPTS}}"

echo "=== lee_coherence: $* ==="
matlab -nodisplay -nosplash -r "\
    try, \
        lee_coherence(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
