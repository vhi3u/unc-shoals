#!/bin/bash
# run_eke_resolution.sh -- is EKE converged between 250 and 125 m? (tools/eke_resolution.m)
#
# Default: the cape-export pilot (params_cape_export.toml), the only runs with
# the same setup at both resolutions: Diamond cape and shoal, B1 summer
# stratification, v0 = 0.20, 25 days, each with its cape-only twin. Averages
# over the last 10 days. Prints EKE by region (lee, upstream, offshore, all,
# the shelf-break line), shoal minus cape, and the 125 / 250 m ratios; writes
# tools/plots/eke_resolution_<name>.png.
#
# Usage (on Derecho or Casper):
#   ./tools/run_eke_resolution.sh
#   ./tools/run_eke_resolution.sh 2>&1 | tee out/eke_resolution.log
# Other runs: ROWS and OPTS, e.g.
#   ROWS="{'A_250_shoal','A_250_cape'; 'A_125_shoal','A_125_cape'}" OPTS="'last', 20, 'name', 'A'" ./tools/run_eke_resolution.sh

set -u
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
cd "$(dirname "$0")"
ROWS="${ROWS:-{'DSX_summer_250_shoal', 'DSX_summer_250_cape'; 'DSX_summer_125_shoal', 'DSX_summer_125_cape'}}"
OPTS="${OPTS:-'last', 10, 'name', 'DSX'}"
echo "=== eke_resolution: $ROWS ==="
matlab -nodisplay -nosplash -r "\
    try, \
        eke_resolution(${ROWS}, ${OPTS}); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
