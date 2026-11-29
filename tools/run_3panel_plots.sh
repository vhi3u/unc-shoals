#!/bin/bash
# run_3panel_plots.sh
#
# Runs the MATLAB 3-panel visualization script for U-velocity, Heat transport,
# and Salt transport comparisons on Casper.
#
# Usage:
#   ./run_3panel_plots.sh

# Load MATLAB modules for the current host.
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?

echo "=== Running 3-Panel Transport Comparison Plots ==="
echo "    Target Directory: /glade/work/nguyen/unc-shoals/animations/"

# Ensure we are in the directory containing the scripts
cd "$(dirname "$0")"

# Execute MATLAB
matlab -nodisplay -nosplash -r "\
    addpath(genpath('cmocean')); \
    try, \
        generate_all_3panel_plots; \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
    end, \
    exit"

echo "=== Done ==="
echo "Check /glade/work/nguyen/unc-shoals/animations/ for resulting .png files."
