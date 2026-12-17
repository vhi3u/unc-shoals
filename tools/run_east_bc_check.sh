#!/bin/bash
# run_east_bc_check.sh -- what does the open east boundary do? (tools/east_bc_check.m)
#
#   bash tools/run_east_bc_check.sh                       # every run of east_bc_test
#   bash tools/run_east_bc_check.sh sponge_test "'runs', {'ST_Wm05_ek_dx250_Lx75','ST_nostrip_dx250_Lx75_50d'}"
#
# Prints Ro, surface v and T at the east boundary against the interior every
# 2 days; writes plots/east_bc_check_<cluster>.png.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
cluster="${1:-east_bc_test}"
extra="${2:+, $2}"
if [ -x /Applications/MATLAB_R2024a.app/bin/matlab ]; then
    matlab=/Applications/MATLAB_R2024a.app/bin/matlab
else
    source "$here/load_matlab.sh" analysis || exit $?
    matlab=matlab
fi
cd "$here"
"$matlab" -nodisplay -nosplash -batch "east_bc_check('cluster', '${cluster}'${extra})"
