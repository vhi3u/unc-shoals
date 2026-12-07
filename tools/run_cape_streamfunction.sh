#!/bin/bash
# run_cape_streamfunction.sh -- recirculation and overturning streamfunctions in cape runs
#
# The time-mean depth-integrated (recirculation) streamfunction psi(x, y) and the
# overturning Psi(x, z) per zone, for each cape+shoal run, its cape-only twin
# and their difference. See tools/cape_streamfunction.m.
#
# Usage:
#   ./run_cape_streamfunction.sh SHOAL:NOSHOAL [SHOAL:NOSHOAL ...]   pairs
#   ./run_cape_streamfunction.sh RUN [RUN ...]                       single runs, no differences
#
#   ./run_cape_streamfunction.sh RG_z4_nu4_shoal:RG_z4_nu4_cape RG_z2_shoal:RG_z2_cape
#
# A RUN is a label, a folder, cluster/label, or a full path; labels are
# searched for under /glade/derecho/scratch/nguyen/unc-shoals/sweep_output at
# any depth. Reads time_avg_3d_*.nc and sweep_metadata_*.nc; needs no rerun.
# Prints a table and writes plots/cape_streamfunction_*.png.
# Extra MATLAB options: set OPTS, e.g. OPTS="'last', 20" ./run_cape_streamfunction.sh ...
# The overturning is the section on the shoal axis; average over y0 +- n sigma
# with OPTS="'band', 1". cmocean and gsw_matlab_v3_06_16 in tools/ are used if present.

set -u
if [ "$#" -lt 1 ]; then
    sed -n '2,22p' "$0"; exit 1
fi

source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?

cd "$(dirname "$0")"

case "$1" in
    *:*) PAIRED=1 ;;
    *)   PAIRED=0 ;;
esac
LIST=""
for r in "$@"; do
    case "$r" in
        *:*) [ "$PAIRED" = 1 ] || { echo "ERROR: mix of pairs and single runs"; exit 1; }
             LIST="${LIST}'${r%%:*}', '${r#*:}'; " ;;
        *)   [ "$PAIRED" = 0 ] || { echo "ERROR: mix of pairs and single runs"; exit 1; }
             LIST="${LIST}'${r}', " ;;
    esac
done
if [ "$PAIRED" = 1 ]; then LIST="{${LIST%; }}"; else LIST="{${LIST%, }}"; fi
EXTRA="${OPTS:+, ${OPTS}}"

echo "=== cape streamfunction: $* ==="
matlab -nodisplay -nosplash -r "\
    if isfolder('cmocean'), addpath(genpath('cmocean')); end; \
    if isfolder('gsw_matlab_v3_06_16'), addpath(genpath('gsw_matlab_v3_06_16')); end; \
    try, \
        cape_streamfunction(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
