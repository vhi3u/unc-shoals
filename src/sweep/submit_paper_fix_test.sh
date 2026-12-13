#!/bin/bash
# submit_paper_fix_test.sh -- the east-boundary and nu4 tests (params_paper_fix_test.toml).
#
#   bash src/sweep/submit_paper_fix_test.sh
#
# Seven 20-day runs on develop (submit_paper_fix_test_derecho.pbs.template) as
# two arrays, 1-4 and 5-7: develop takes arrays of at most 4 ("Array job
# exceeds server or queue size limit"); -J on the command line overrides the
# template's. Then their animations (vis_paper_fix_test.pbs.template, afterany
# on both). Plain qsub templates; run from
# the repo root on a Derecho login node. Compare each animation with the
# matching paper_sweep run over its first 20 days (see the table's header).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_fix_test
r1=$(qsub -J 1-4 "$d/submit_paper_fix_test_derecho.pbs.template")
echo "queued ${r1}  runs 1-4 (paper_fix_test)"
r2=$(qsub -J 5-7 "$d/submit_paper_fix_test_derecho.pbs.template")
echo "queued ${r2}  runs 5-7"
vid=$(qsub -W depend=afterany:${r1}:${r2} "$d/vis_paper_fix_test.pbs.template")
echo "queued ${vid}  (vis_paper_fix_test.pbs.template), held until both arrays finish"
echo "Check: qstat -u \$USER. Logs: out/sweep/paper_fix_test/ft_<N>.log, vis_sweep.log"
