#!/bin/bash
# run_vis_overturning_recirc.sh
#
# Generates the overturning (x-z, on density) and recirculation (x-y)
# streamfunction figure for the reference case on Casper.
#
# Usage:
#   ./run_vis_overturning_recirc.sh [cluster_name]

CLUSTER_NAME="${1:-cluster_Fnnie_1_19}"

# Load MATLAB modules for the current host.
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?

echo "=== Running Overturning / Recirculation Figure ==="
echo "    Cluster:          ${CLUSTER_NAME}"
echo "    Output Directory: /glade/work/nguyen/unc-shoals/animations/"

# Run from the tools directory so the toolbox paths resolve
cd "$(dirname "$0")"

# Run MATLAB in non-interactive mode
matlab -nodisplay -nosplash -r "\
    addpath(genpath('gsw_matlab_v3_06_16')); \
    addpath(genpath('cmocean')); \
    try, \
        fprintf('--- Generating overturning/recirculation for ${CLUSTER_NAME} ---\n'); \
        vis_overturning_recirc('${CLUSTER_NAME}', 'run', 'Zs5_Ls40k', 'clipped', true); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
    end; \
    exit"

echo "=== Finished processing ${CLUSTER_NAME} ==="

