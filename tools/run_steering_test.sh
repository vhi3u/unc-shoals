#!/bin/bash
# run_steering_test.sh -- the geometric steering test (tools/steering_test.m)
# on the finished bathymetry sweeps, on Derecho/Casper.
#
#   bash tools/run_steering_test.sh            the default run list: PT1B, CP, PT2E
#   bash tools/run_steering_test.sh 20         ... averaging the last 20 days
#
# Reads sweep_output on scratch; writes plots/steering_test_bathy.png and .csv.
LAST="${1:-30}"
TOOLDIR="/glade/work/nguyen/unc-shoals/tools/"
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
echo "=== steering_test (last ${LAST} days) ==="
cd "${TOOLDIR}"
matlab -nodisplay -nosplash -batch "\
    addpath(genpath('cmocean')); \
    steering_test('default', 'last', ${LAST}, 'name', 'bathy');"
echo "=== steering_test finished: plots/steering_test_bathy.{png,csv} ==="
