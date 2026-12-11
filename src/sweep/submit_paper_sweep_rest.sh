#!/bin/bash
# submit_paper_sweep_rest.sh -- the rest of the paper sweep (params_paper_sweep.toml runs 3-28).
#
#   bash src/sweep/submit_paper_sweep_rest.sh
#
# Run this after the test round (submit_paper_sweep_test.sh) has finished and
# its two runs look right. Runs 3-28 as one array on the develop queue, 8 at a
# time (submit_paper_sweep_derecho.pbs.template, 3 h each, ~1 h per 50 days), then
# the animations of the whole sweep (vis_paper_sweep.pbs.template, afterany;
# it redraws runs 1-2 too). Plain qsub templates. Run from the repo root on a
# Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
rid=$(qsub "$d/submit_paper_sweep_derecho.pbs.template")
echo "queued ${rid}  runs 3-28"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep.pbs.template")
echo "queued ${vid}  (vis_paper_sweep.pbs.template), held until ${rid} finishes"
echo "Check: qstat -u \$USER   (held jobs show H)"
