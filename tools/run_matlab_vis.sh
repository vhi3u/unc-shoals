#!/bin/bash
# run_matlab_vis.sh — Load MATLAB and generate shoals visualizations on Casper
#   Runs: vishoals (8-panel animation) + offshore_flux (time-avg flux plot) + vis_ke_eke (energy maps)
#
# Usage:
#   ./run_matlab_vis.sh periodic_hpc_shoals1
#   ./run_matlab_vis.sh bounded_hpc_shoals2

RUN_TAG="${1:?Usage: $0 <run_tag>  (e.g. periodic_hpc_shoals1)}"
DATADIR="/glade/derecho/scratch/nguyen/unc-shoals/"
ANIMDIR="/glade/work/nguyen/unc-shoals/animations/"
PLOTDIR="/glade/work/nguyen/unc-shoals/plots/"
TOOLDIR="/glade/work/nguyen/unc-shoals/tools/"

# Load modules
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" video || exit $?

echo "=== Running visualizations for run_tag: ${RUN_TAG} ==="
echo "    Data dir:  ${DATADIR}"
echo "    Output dirs: ${ANIMDIR} (movie), ${PLOTDIR} (figures)"

cd "${TOOLDIR}"

matlab -nodisplay -nosplash -r "\
    addpath(genpath('gsw_matlab_v3_06_16')); \
    addpath(genpath('cmocean')); \
    vishoals('${RUN_TAG}', \
        'datadir', '${DATADIR}', \
        'outdir', '${ANIMDIR}', \
        'isopycnals', true, \
        'rho_levels', 22.5:0.1:25.0, 'fps', 5); \
    offshore_flux('${RUN_TAG}', \
        'datadir', '${DATADIR}', \
        'outdir', '${PLOTDIR}'); \
    vis_ke_eke('${RUN_TAG}', \
        'datadir', '${DATADIR}', \
        'outdir', '${PLOTDIR}'); \
    exit"

echo "=== Done ==="

