#!/bin/bash
# run_offshore_eke.sh -- offshore vs wake eddy energy, shoal vs cape-only twins
#
# Is the offshore eddy field spin-up, shoal export or background? See
# tools/offshore_eke.m.
#
# Usage:
#   ./run_offshore_eke.sh SHOAL:CAPE [SHOAL:CAPE ...]   pairs
#   ./run_offshore_eke.sh RUN [RUN ...]                 single runs, no verdicts
#   ./run_offshore_eke.sh                               the DSE pairs
#
#   ./run_offshore_eke.sh DSE_v0050_shoal:DSE_v0050_cape DSV_v0050_shoal:DSV_v0050_cape
#
# A RUN is a label, a folder, cluster/label, or a full path; labels are
# searched for under /glade/derecho/scratch/nguyen/unc-shoals/sweep_output at
# any depth. Reads top_*.nc (6-hourly surface slices) and sweep_metadata_*.nc;
# needs no rerun. Prints a table and writes animations/offshore_eke_*.png.
# Extra MATLAB options: set OPTS, e.g.
#   OPTS="'offshore_x', [60 78]" ./run_offshore_eke.sh ...   move the offshore box (km)
#   OPTS="'runmean', 5" ./run_offshore_eke.sh ...            5-day running mean

set -u
[ "$#" -ge 1 ] || set -- DSE_v0050_shoal:DSE_v0050_cape DSE_v0075_shoal:DSE_v0075_cape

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

echo "=== offshore_eke: $* ==="
matlab -nodisplay -nosplash -r "\
    try, \
        offshore_eke(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
