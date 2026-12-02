#!/bin/bash
# run_bottom_cells_compare.sh -- read the channel tests of src/test_bottom_cells.jl
#
# GridFittedBottom vs PartialCellBottom, log-law vs fixed C_d, and the
# self-similarity check (lengths and V0 times s). See tools/bottom_cells_compare.m.
#
# Usage:
#   ./run_bottom_cells_compare.sh            the derecho scratch output (sweep_output/bottom_cells)
#   ./run_bottom_cells_compare.sh DIR        another output folder
#
# Prints a table and the three answers; writes plots/bottom_cells_*.png.

set -u
source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
cd "$(dirname "$0")"
ROOT="${1:-}"

echo "=== bottom_cells_compare: ${ROOT:-default} ==="
matlab -nodisplay -nosplash -r "\
    try, \
        bottom_cells_compare('${ROOT}'); \
    catch ME, \
        fprintf('Error: %s\n', ME.message); \
        fprintf('%s\n', getReport(ME, 'extended')); \
    end; \
    exit"
echo "=== done ==="
