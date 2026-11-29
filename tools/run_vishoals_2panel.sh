#!/bin/bash
# run_vishoals_2panel.sh — Load MATLAB and generate 2-panel shoals visualizations on Casper
#
# Usage:
#   ./run_vishoals_2panel.sh periodic_hpc_shoals1
#   ./run_vishoals_2panel.sh bounded_hpc_shoals2

RUN_TAG="${1:?Usage: $0 <run_tag>  (e.g. periodic_hpc_shoals1)}"
DATADIR="/glade/derecho/scratch/nguyen/unc-shoals/"
OUTDIR="/glade/work/nguyen/unc-shoals/animations/"
TOOLDIR="/glade/work/nguyen/unc-shoals/tools/"

# Load modules
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" video || exit $?

echo "=== Running vishoals_2panel for run_tag: ${RUN_TAG} ==="
echo "    Data dir:  ${DATADIR}"
echo "    Output dir: ${OUTDIR}"

cd "${TOOLDIR}"

matlab -nodisplay -nosplash -r "\
    addpath(genpath('gsw_matlab_v3_06_16')); \
    addpath(genpath('cmocean')); \
    vishoals_2panel('${RUN_TAG}', \
        'datadir', '${DATADIR}', \
        'outdir', '${OUTDIR}', \
	'velocity_field', 'v'); \
    exit"

echo "=== Done ==="

