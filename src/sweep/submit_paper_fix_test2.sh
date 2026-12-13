#!/bin/bash
# submit_paper_fix_test2.sh -- the second test round: wide offshore strip, stronger nu4 (params_paper_fix_test2.toml).
#
#   bash src/sweep/submit_paper_fix_test2.sh
#
# Eight 20-day runs on develop (submit_paper_fix_test2_derecho.pbs.template) as
# two arrays, 1-4 and 5-8: develop takes arrays of at most 4 ("Array job
# exceeds server or queue size limit"); -J on the command line overrides the
# template's. Then their animations (vis_paper_fix_test2.pbs.template, afterany
# on both). Plain qsub templates; run from
# the repo root on a Derecho login node. Compare each animation with the
# matching paper_sweep run over its first 20 days (see the table's header).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_fix_test2
r1=$(qsub -J 1-4 "$d/submit_paper_fix_test2_derecho.pbs.template")
echo "queued ${r1}  runs 1-4 (paper_fix_test2)"
r2=$(qsub -J 5-8 "$d/submit_paper_fix_test2_derecho.pbs.template")
echo "queued ${r2}  runs 5-8"
vid=$(qsub -W depend=afterany:${r1}:${r2} "$d/vis_paper_fix_test2.pbs.template")
echo "queued ${vid}  (vis_paper_fix_test2.pbs.template), held until both arrays finish"
echo "Check: qstat -u \$USER. Logs: out/sweep/paper_fix_test2/ft2_<N>.log, vis_sweep.log"
