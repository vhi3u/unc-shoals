#!/bin/bash
# run_les_rotation.sh -- cyclonic vs anticyclonic LES: dissipation, mixing, PV, Ro
#
# Chor & Wenegrat (2025)-style comparison of LES runs with the Oceanostics
# output (src/les_diagnostics.jl); see tools/les_rotation.m.
#
# Usage:
#   ./run_les_rotation.sh                       the rotation pair (LES2p_DS_summer_S0_f2_cyc, _acyc)
#   ./run_les_rotation.sh RUN [RUN ...]         run folders under the LES output root
#
# Reads metadata.nc, midshelf.nc and time_avg_3d.nc in each run folder under
# /glade/derecho/scratch/nguyen/unc-shoals/les. Prints a table and writes
# animations/les_rotation_maps_*.png and animations/les_rotation_*.png.
# Extra MATLAB options: set OPTS, e.g. OPTS="'stats', 20" ./run_les_rotation.sh

set -u
[ "$#" -ge 1 ] || set -- LES2p_DS_summer_S0_f2_cyc LES2p_DS_summer_S0_f2_acyc

source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?

cd "$(dirname "$0")"

LIST=""
for r in "$@"; do LIST="${LIST}'${r}', "; done
LIST="{${LIST%, }}"
EXTRA="${OPTS:+, ${OPTS}}"

echo "=== les_rotation: $* ==="
matlab -nodisplay -nosplash -r "\
    addpath(genpath('cmocean')); \
    try, \
        les_rotation(${LIST}${EXTRA}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
