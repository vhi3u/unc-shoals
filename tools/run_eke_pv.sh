#!/bin/bash
# run_eke_pv.sh -- EKE and Ertel PV sections at one depth, one column per run
#
# Chor & Wenegrat (2025) Figs. 3/5 for our runs; see tools/eke_pv.m.
#
# Usage:
#   ./run_eke_pv.sh SHOAL:CAPE [SHOAL:CAPE ...]   pairs (columns pair by pair)
#   ./run_eke_pv.sh RUN [RUN ...]                 single runs
#   ./run_eke_pv.sh                               the DSE pairs
#
#   ./run_eke_pv.sh DSE_v0050_shoal:DSE_v0050_cape DSE_v0075_shoal:DSE_v0075_cape
#
# A RUN is a label, a folder, cluster/label, or a full path; labels are
# searched for under /glade/derecho/scratch/nguyen/unc-shoals/sweep_output at
# any depth. Reads time_avg_3d_*.nc and sweep_metadata_*.nc; needs no rerun.
# Prints a table and writes animations/eke_pv_*.png.
# Extra MATLAB options: set OPTS, e.g.
#   OPTS="'windows', 4" ./run_eke_pv.sh ...      last 4 windows (20 days)
#   OPTS="'z', -4" ./run_eke_pv.sh ...           near-surface section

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

echo "=== eke_pv: $* ==="
matlab -nodisplay -nosplash -r "\
    addpath(genpath('cmocean')); \
    try, \
        eke_pv(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
