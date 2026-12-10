#!/bin/bash
# run_steering_test.sh -- the geometric steering test (tools/steering_test.m)
# on finished runs, on Derecho/Casper.
#
#   bash tools/run_steering_test.sh              bathy: PT1B, CP, PT2E; eps fitted
#   bash tools/run_steering_test.sh front        IF_ideal, IF_b1 against PT2E_Zs0_L10
#                                                and PT2E_cape; eps held at the bathy fit
#   bash tools/run_steering_test.sh bathy 20     ... averaging the last 20 days
#   bash tools/run_steering_test.sh 20           (same as: bathy 20)
#
# Reads sweep_output on scratch; writes plots/steering_test_<set>.png and .csv.
SET="bathy"; LAST=30
if [[ "${1:-}" =~ ^[0-9.]+$ ]]; then LAST="$1"; elif [ -n "${1:-}" ]; then SET="$1"; LAST="${2:-30}"; fi
EPS_BATHY=0.645     # the bathy fit (12 shoal runs, last 30 days, 2026-12-10)
case "${SET}" in
    bathy) RUNS="'default'"; EXTRA="" ;;
    front) RUNS="'front'";   EXTRA=", 'eps', ${EPS_BATHY}" ;;
    *) echo "run_steering_test.sh: unknown set '${SET}' (bathy | front)" >&2; exit 1 ;;
esac
TOOLDIR="/glade/work/nguyen/unc-shoals/tools/"
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
echo "=== steering_test ${SET} (last ${LAST} days) ==="
cd "${TOOLDIR}"
matlab -nodisplay -nosplash -batch "\
    addpath(genpath('cmocean')); \
    steering_test(${RUNS}, 'last', ${LAST}, 'name', '${SET}'${EXTRA});"
echo "=== steering_test finished: plots/steering_test_${SET}.{png,csv} ==="
