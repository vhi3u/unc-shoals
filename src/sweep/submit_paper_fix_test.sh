#!/bin/bash
# submit_paper_fix_test.sh -- the east-boundary and nu4 tests (params_paper_fix_test.toml).
#
#   bash src/sweep/submit_paper_fix_test.sh
#
# Seven 20-day runs as one array on develop
# (submit_paper_fix_test_derecho.pbs.template), then their animations
# (vis_paper_fix_test.pbs.template, afterany). Plain qsub templates; run from
# the repo root on a Derecho login node. Compare each animation with the
# matching paper_sweep run over its first 20 days (see the table's header).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_fix_test
rid=$(qsub "$d/submit_paper_fix_test_derecho.pbs.template")
echo "queued ${rid}  runs 1-7 (paper_fix_test)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_fix_test.pbs.template")
echo "queued ${vid}  (vis_paper_fix_test.pbs.template), held until ${rid} finishes"
echo "Check: qstat -u \$USER. Logs: out/sweep/paper_fix_test/ft_<N>.log, vis_sweep.log"
