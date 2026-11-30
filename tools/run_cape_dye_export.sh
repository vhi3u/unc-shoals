#!/bin/bash
# run_cape_dye_export.sh -- where shelf water goes: passive-dye export, shoal vs cape-only twins
#
# Shelf-water dye through the shelf break, a line 10 km farther out, and the
# north gate on and off the shelf; the exported share E. See tools/cape_dye_export.m.
#
# Usage:
#   ./run_cape_dye_export.sh SHOAL:CAPE [SHOAL:CAPE ...]   pairs
#   ./run_cape_dye_export.sh RUN [RUN ...]                 single runs, no differences
#   ./run_cape_dye_export.sh                               the DSE pairs
#
# A RUN is a label, a folder, cluster/label, or a full path; labels are
# searched for under /glade/derecho/scratch/nguyen/unc-shoals/sweep_output at
# any depth. Needs a cape_dye run (cape_south/shelf/outer/north/storage.nc).
# Prints a table and writes animations/cape_dye_export_*.png.
# Extra MATLAB options: set OPTS, e.g. OPTS="'last', 20" ./run_cape_dye_export.sh ...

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

echo "=== cape dye export: $* ==="
matlab -nodisplay -nosplash -r "\
    addpath(genpath('cmocean')); \
    try, \
        cape_dye_export(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
