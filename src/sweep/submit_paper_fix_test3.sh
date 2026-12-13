#!/bin/bash
# submit_paper_fix_test3.sh -- the third test round: tau = -+0.05 with the 40 km
# east strip (open and walled east), and a weaker south inflow strip at v0 = 0.15
# (params_paper_fix_test3.toml).
#
#   bash src/sweep/submit_paper_fix_test3.sh
#
# Five 20-day runs on develop (submit_paper_fix_test3_derecho.pbs.template) as
# two arrays, 1-3 (the strong winds) and 4-5 (the inflow strip): develop takes
# arrays of at most 4, and PBS refuses a one-element array; -J on the command
# line overrides the template's. Then their animations
# (vis_paper_fix_test3.pbs.template, afterany on both). Plain qsub templates;
# run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_fix_test3
r1=$(qsub -J 1-3 "$d/submit_paper_fix_test3_derecho.pbs.template")
echo "queued ${r1}  runs 1-3 (paper_fix_test3: tau -+0.05)"
r2=$(qsub -J 4-5 "$d/submit_paper_fix_test3_derecho.pbs.template")
echo "queued ${r2}  runs 4-5 (v0 0.15, inflow strip 24 h, 12 h)"
vid=$(qsub -W depend=afterany:${r1}:${r2} "$d/vis_paper_fix_test3.pbs.template")
echo "queued ${vid}  (vis_paper_fix_test3.pbs.template), held until both arrays finish"
echo "Check: qstat -u \$USER. Logs: out/sweep/paper_fix_test3/ft3_<N>.log, vis_sweep.log"
