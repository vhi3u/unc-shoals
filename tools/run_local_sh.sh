#!/bin/bash
# run_local_sh.sh -- does wind kill the wake by moving the local slope Burger number?
#
# Local S_h = N H / (f L) in the inflow, at the shoal flanks and in the lee, against
# the wake (lee EKE net of the inflow's, per V_in^2), per run; the inflow side
# follows the current (wind can stall or reverse it). See tools/local_sh.m.
#
# Usage:
#   ./run_local_sh.sh                                  the weak-wind cluster + its unforced reference
#   ./run_local_sh.sh CLUSTER [CLUSTER/LABEL ...]      any clusters and single runs
#
#   ./run_local_sh.sh cluster_weakwind250_120 cluster_res250_120/R250_Zs05
#
# Reads time_avg_3d_*.nc (and top_*.nc for EKE when the 3D file has no uu/vv)
# and sweep_metadata_*.nc under the sweep_output root; needs no rerun.
# Prints a table and writes plots/local_sh_*.png.
# Extra MATLAB options: set OPTS, e.g. OPTS="'windows', 6" ./run_local_sh.sh

set -u
[ "$#" -ge 1 ] || set -- cluster_weakwind250_120 cluster_res250_120/R250_Zs05

source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
cd "$(dirname "$0")"

LIST=""
for r in "$@"; do LIST="${LIST}'${r}', "; done
LIST="{${LIST%, }}"
EXTRA="${OPTS:+, ${OPTS}}"

echo "=== local_sh: $* ==="
matlab -nodisplay -nosplash -r "\
    try, \
        local_sh(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
