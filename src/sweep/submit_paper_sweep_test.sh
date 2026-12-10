#!/bin/bash
# submit_paper_sweep_test.sh -- the paper sweep's test round (params_paper_sweep.toml runs 1-2).
#
#   bash src/sweep/submit_paper_sweep_test.sh
#
# PS_R (the reference) and PS_Wp02 (the first wind run under the open
# boundaries) as one array on the develop queue
# (submit_paper_sweep_test_derecho.pbs.template), then their animations
# (vis_paper_sweep.pbs.template, afterany) and a quick health check
# (check_paper_sweep_test.pbs.template, afterany: tools/run_test_round_check.sh).
# Plain qsub templates. Run from the repo root on a Derecho login node.
#
# Then read out/sweep/paper_sweep/check_test_round.log, which ends ALL PASS or
# SOMETHING TO LOOK AT. It checks:
#   - both runs reached day 50, with finite fields and sane speeds, and settled
#     over days 20-50;
#   - the volume budget of the box between the strips and the east edge;
#   - PS_Wp02: no Ekman flow piling up at the east boundary (surface layer at
#     the edge against x = 80 km and tau/(rho0 f)), and its inflow against PS_R's;
#   - PS_R steers like the earlier Zs 0 shoal runs (steering_test, eps 0.645).
# Then look at the animations and plots/test_round_check_paper_sweep_test.png.
# If all is well: bash src/sweep/submit_paper_sweep_rest.sh
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
tid=$(qsub "$d/submit_paper_sweep_test_derecho.pbs.template")
echo "queued ${tid}  runs 1-2 (PS_R, PS_Wp02), the test round"
vid=$(qsub -W depend=afterany:${tid} "$d/vis_paper_sweep.pbs.template")
echo "queued ${vid}  (vis_paper_sweep.pbs.template), held until ${tid} finishes"
cid=$(qsub -W depend=afterany:${tid} "$d/check_paper_sweep_test.pbs.template")
echo "queued ${cid}  (check_paper_sweep_test.pbs.template), held until ${tid} finishes"
echo "  -> out/sweep/paper_sweep/check_test_round.log"
echo "Check: qstat -u \$USER   (held jobs show H). When they are done and look right:"
echo "  bash src/sweep/submit_paper_sweep_rest.sh"
