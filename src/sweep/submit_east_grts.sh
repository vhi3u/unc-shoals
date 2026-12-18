#!/bin/bash
# submit_east_grts.sh -- sponge_test runs 17-19 (no east strip, zero-gradient
# u, T, S at x = Lx; no wind, tau -0.05, +0.05), then their animations.
#
#   bash src/sweep/submit_east_grts.sh
#
# 17-19 as an array on develop (sponge_test_grts.pbs.template, 1.25 h), then
# the animations on a CPU node (vis_east_grts.pbs.template, afterany). Run from
# the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/sponge_test
rg=$(qsub "$d/sponge_test_grts.pbs.template"); echo "queued ${rg}  runs 17-19 (zero-gradient east)"
vid=$(qsub -W depend=afterany:${rg} "$d/vis_east_grts.pbs.template")
echo "queued ${vid}  (vis_east_grts.pbs.template), held until the runs finish"
echo "Logs: out/sweep/sponge_test/sponge_test_17.log .. _19.log, vis_<label>.log; animations in animations/"
