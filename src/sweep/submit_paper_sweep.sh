#!/bin/bash
# submit_paper_sweep.sh -- the paper sweep (params_paper_sweep.toml), then its animations.
#
#   bash src/sweep/submit_paper_sweep.sh
#
# All 28 runs as one array on the main queue (develop refuses arrays larger
# than two): submit_paper_sweep_derecho.pbs.template, 2 h each (~1 h per 50
# days). Then the animation job (vis_paper_sweep.pbs.template, one CPU node,
# four at a time), held, afterany, until the array is done. Plain qsub
# templates. Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
rid=$(qsub "$d/submit_paper_sweep_derecho.pbs.template")
echo "queued ${rid}  runs 1-28"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep.pbs.template")
echo "queued ${vid}  (vis_paper_sweep.pbs.template), held until ${rid} finishes"
echo "Check: qstat -u \$USER   (held jobs show H)"
