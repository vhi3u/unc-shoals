#!/bin/bash
# submit_east_visc.sh -- sponge_test runs 22-24 (zero-gradient east with a
# viscous-only strip, no wind 50 d and tau -0.05 20 d; 23 no strip, no wind,
# 50 d), then their animations.
#
#   bash src/sweep/submit_east_visc.sh
#
# 22-24 as an array on develop (sponge_test_visc.pbs.template, 2.5 h), then
# the animations on a CPU node (vis_east_visc.pbs.template, afterany). Run from
# the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/sponge_test
rg=$(qsub "$d/sponge_test_visc.pbs.template"); echo "queued ${rg}  runs 22-24 (viscous east strip)"
vid=$(qsub -W depend=afterany:${rg} "$d/vis_east_visc.pbs.template")
echo "queued ${vid}  (vis_east_visc.pbs.template), held until the runs finish"
echo "Logs: out/sweep/sponge_test/sponge_test_22.log .. _24.log, vis_<label>.log; animations in animations/"
