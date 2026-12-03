#!/bin/bash
# run_offshore_waves.sh -- offshore isotherm wiggles: resolved internal waves or grid noise?
#
# Spectrum along x of the isotherm displacement and w on the midy section,
# offshore of the shelf break, inshore of the east sponge. See tools/offshore_waves.m.
#
# Usage:
#   ./run_offshore_waves.sh RUN [RUN ...]
#   ./run_offshore_waves.sh RG_z4_shoal RG_z2_shoal RG_z2_ofs_shoal
#
# A RUN is a label, a folder, cluster/label, or a full path; labels are
# searched for under /glade/derecho/scratch/nguyen/unc-shoals/sweep_output at
# any depth. Prints a table and writes plots/offshore_waves_*.png.
# Extra MATLAB options: set OPTS, e.g. OPTS="'last', 20, 'name', 'rough'" ./run_offshore_waves.sh ...

set -u
if [ "$#" -lt 1 ]; then
    sed -n '2,14p' "$0"; exit 1
fi

source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?

cd "$(dirname "$0")"

LIST=""
for r in "$@"; do LIST="${LIST}'${r}', "; done
LIST="{${LIST%, }}"
EXTRA="${OPTS:+, ${OPTS}}"

echo "=== offshore waves: $* ==="
matlab -nodisplay -nosplash -r "\
    try, \
        offshore_waves(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
