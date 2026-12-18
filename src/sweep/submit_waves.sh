#!/bin/bash
# submit_waves.sh -- sponge_test runs 25-27 (run 22, 30 d: inflow strip 48 h,
# nu4 9e4, both), then their animations.
#
#   bash src/sweep/submit_waves.sh
#
# 25-27 as an array on develop (sponge_test_waves.pbs.template, 1.5 h), then
# the animations on a CPU node (vis_waves.pbs.template, afterany). Run from
# the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/sponge_test
rg=$(qsub "$d/sponge_test_waves.pbs.template"); echo "queued ${rg}  runs 25-27 (offshore waves)"
vid=$(qsub -W depend=afterany:${rg} "$d/vis_waves.pbs.template")
echo "queued ${vid}  (vis_waves.pbs.template), held until the runs finish"
echo "Logs: out/sweep/sponge_test/sponge_test_25.log .. _27.log, vis_<label>.log; animations in animations/"
