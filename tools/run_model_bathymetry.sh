#!/bin/bash
# run_model_bathymetry.sh -- the bottom a run's model uses, as a 3D MATLAB .fig
#
# One flat tile per grid cell at bottom_height from the run's top_*.nc (the
# grid's own bottom, after Oceananigans' partial-cell rule), no interpolation.
# See tools/model_bathymetry_fig.m.
#
# Usage:
#   ./run_model_bathymetry.sh RUN [RUN ...]
#   ./run_model_bathymetry.sh RG_z4_nu4_shoal RG_z4_nu4_cape
#
# Writes plots/model_bathymetry_<label>.fig. Extra MATLAB options: set OPTS,
# e.g. OPTS="'exag', 500" ./run_model_bathymetry.sh RG_z4_nu4_shoal

set -u
if [ "$#" -lt 1 ]; then
    sed -n '2,13p' "$0"; exit 1
fi

source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?

cd "$(dirname "$0")"
EXTRA="${OPTS:+, ${OPTS}}"

for r in "$@"; do
    echo "=== model bathymetry: $r ==="
    matlab -nodisplay -nosplash -r "\
        if isfolder('cmocean'), addpath(genpath('cmocean')); end; \
        try, \
            model_bathymetry_fig('${r}'${EXTRA}); \
        catch ME, \
            fprintf('Error: %s\n', ME.message); \
            fprintf('%s\n', getReport(ME, 'extended')); \
        end; \
        exit"
done
echo "=== done ==="
