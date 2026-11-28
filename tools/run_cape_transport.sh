#!/bin/bash
# run_cape_transport.sh -- the shoal's contribution to offshore transport in cape runs
#
# Offshore transport through the shelf break (x = jet_xs, 47 km in the DSN
# runs), for each cape+shoal run against its cape-only twin
# (params_cape_noshoal.toml). See tools/cape_transport.m.
#
# Usage:
#   ./run_cape_transport.sh SHOAL:NOSHOAL [SHOAL:NOSHOAL ...]   pairs
#   ./run_cape_transport.sh RUN [RUN ...]                       single runs, no differences
#
#   ./run_cape_transport.sh DSN_cape_v020_N2x38_bt_os:DSN_cape_v020_N2x38_ns \
#                           DSN_cape_v020_N2x6_bt_os:DSN_cape_v020_N2x6_ns \
#                           DSN_cape_v010_N2x38_bt_os:DSN_cape_v010_N2x38_ns
#
# A RUN is a label, a folder, cluster/label, or a full path; labels are
# searched for under /glade/derecho/scratch/nguyen/unc-shoals/sweep_output at
# any depth. Reads time_avg_3d_*.nc and sweep_metadata_*.nc; needs no rerun.
# Prints a table and writes animations/cape_transport_*.png.
# Extra MATLAB options: set OPTS, e.g. OPTS="'last', 20" ./run_cape_transport.sh ...

set -u
if [ "$#" -lt 1 ]; then
    sed -n '2,22p' "$0"; exit 1
fi

module purge
module load ncarenv-basic/23.10
module load ncarenv/23.10
module load matlab/R2024a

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

echo "=== cape transport: $* ==="
matlab -nodisplay -nosplash -r "\
    try, \
        cape_transport(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
