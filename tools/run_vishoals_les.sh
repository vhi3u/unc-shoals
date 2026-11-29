#!/bin/bash
# run_vishoals_les.sh — the vishoals animation for an LES run
# (src/les_diamond_real.jl), on Derecho or Casper.
#
# Usage:
#   ./run_vishoals_les.sh <simname>
#   ./run_vishoals_les.sh LES2p_DS_summer_S0_f2
#
# The LES writes top.nc and axis_xz.nc with u, v, w on faces, ωz and buoyancy
# b, and no T/S, so vishoals cannot read it directly. This first converts the
# slices (tools/les_to_vishoals.jl) into top_<simname>.nc and
# midy_<simname>.nc in the run directory, with u_c, v_c, w_c, Ro = ωz/f and
# KE on cell centres, then runs vishoals, which draws its no-T/S layout:
# u, v, Ro and KE, surface XY and the XZ section along the shoal axis.
#
# 'clipped' is OFF: vishoals' clip window (x 0-100 km, y 20-200 km) is for
# the sweep domain; the LES is in its own (scaled) model units.
# Colour limits (each applies to the XY and XZ panels alike); override per run:
#   CLIMU="[-1, 1]" CLIMV="[-1, 1]" CLIMRO="[-2, 2]" ./run_vishoals_les.sh <simname>
# u and v default to +-0.5 m/s: the auto scale is set by the largest value in
# the run (~1 m/s spikes at the cape tip), which washes out the wake.

set -eu

SIMNAME="${1:?Usage: $0 <simname>  (e.g. LES2p_DS_summer_S0_f2)}"
CLIMRO="${CLIMRO:-[-1.0, 1.0]}"
CLIMU="${CLIMU:-[-0.5, 0.5]}"
CLIMV="${CLIMV:-[-0.5, 0.5]}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LES_ROOT="/glade/derecho/scratch/nguyen/unc-shoals/les"
[ -d "/glade/derecho/scratch/nguyen" ] || LES_ROOT="${ROOT}/les_output"
DATADIR="${LES_ROOT}/${SIMNAME}"
OUTDIR="${ROOT}/animations/"

for f in top.nc axis_xz.nc metadata.nc; do
    if [ ! -f "${DATADIR}/${f}" ]; then
        echo "ERROR: ${DATADIR}/${f} not found." >&2
        echo "Runs in ${LES_ROOT}:" >&2
        ls -1 "${LES_ROOT}" >&2 || true
        exit 1
    fi
done

# 1. convert (needs Julia; load_matlab.sh purges modules, so this goes first)
if ! command -v julia >/dev/null 2>&1; then
    module load ncarenv/24.12 julia/1.11.2
fi
echo "=== Converting LES slices in ${DATADIR} ==="
julia --project="${ROOT}" "${ROOT}/tools/les_to_vishoals.jl" "${DATADIR}"

# 2. animate
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" video || exit $?
echo "=== Running vishoals for ${SIMNAME} ==="
echo "    Data dir:   ${DATADIR}"
echo "    Output dir: ${OUTDIR}"
echo "    climu:      ${CLIMU}"
echo "    climv:      ${CLIMV}"
echo "    climRo:     ${CLIMRO}"
cd "${ROOT}/tools"
matlab -nodisplay -nosplash -r "\
    addpath(genpath('gsw_matlab_v3_06_16')); \
    addpath(genpath('cmocean')); \
    addpath(genpath('pmkmp')); \
    try, \
        vishoals('${SIMNAME}', \
            'datadir', '${DATADIR}', \
            'outdir', '${OUTDIR}', \
            'full_panel', true, \
            'fps', 15, \
            'climu', ${CLIMU}, \
            'climv', ${CLIMV}, \
            'climRo', ${CLIMRO}, \
            'clipped', false); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
        exit(1); \
    end; \
    exit" || exit $?

echo "=== Done ==="
