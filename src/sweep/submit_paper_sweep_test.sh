#!/bin/bash
# submit_paper_sweep_test.sh -- the paper sweep's test round (params_paper_sweep.toml runs 1-2).
#
#   bash src/sweep/submit_paper_sweep_test.sh
#
# PS_R (the reference) and PS_Wp02 (the first wind run under the open
# boundaries) as one array on the develop queue
# (submit_paper_sweep_test_derecho.pbs.template), then their animations
# (vis_paper_sweep.pbs.template, afterany). Plain qsub templates. Run from the
# repo root on a Derecho login node.
#
# Then check, before the rest:
#   - both runs reached day 50 (out/sweep/paper_sweep/ps_1.log, ps_2.log);
#   - PS_Wp02: no Ekman flow piling up at the east boundary or in the south
#     strip (its animation, and u near x = 95 km);
#   - PS_R steers like the earlier Zs 0 shoal runs (bash tools/run_steering_test.sh).
# If all is well: bash src/sweep/submit_paper_sweep_rest.sh
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
tid=$(qsub "$d/submit_paper_sweep_test_derecho.pbs.template")
echo "queued ${tid}  runs 1-2 (PS_R, PS_Wp02), the test round"
vid=$(qsub -W depend=afterany:${tid} "$d/vis_paper_sweep.pbs.template")
echo "queued ${vid}  (vis_paper_sweep.pbs.template), held until ${tid} finishes"
echo "Check: qstat -u \$USER   (held jobs show H). When they are done and look right:"
echo "  bash src/sweep/submit_paper_sweep_rest.sh"
