#!/bin/bash
# run_eke_surface.sh -- surface EKE of the last averaged window
# (tools/eke_surface_map.m), side by side on one colour scale, on Derecho/Casper.
#
#   bash tools/run_eke_surface.sh            IF_b1 and IF_ideal
#   bash tools/run_eke_surface.sh control    ... and PT2E_Zs0_L10 (no front)
#
# Reads sweep_output on scratch; writes plots/eke_surface_front.png
# (or eke_surface_front_control.png).
case "${1:-}" in
    "")      SET="'front'";         NAME="front" ;;
    control) SET="'front+control'"; NAME="front_control" ;;
    *) echo "run_eke_surface.sh: unknown option '$1' (none | control)" >&2; exit 1 ;;
esac
TOOLDIR="/glade/work/nguyen/unc-shoals/tools/"
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
echo "=== eke_surface_map ${NAME} ==="
cd "${TOOLDIR}"
matlab -nodisplay -nosplash -batch "\
    addpath(genpath('cmocean')); \
    eke_surface_map(${SET}, 'name', '${NAME}');"
echo "=== eke_surface_map finished: plots/eke_surface_${NAME}.png ==="
