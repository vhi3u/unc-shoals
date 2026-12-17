#!/bin/bash
# submit_east_bc.sh -- sponge_test run 12 (no east strip, no wind) and runs
# 13-16 (no strip, wind +-0.05, Ekman exterior u or u -> 0), then their
# animations.
#
#   bash src/sweep/submit_east_bc.sh
#
# Run 12 alone (sponge_test_nostrip.pbs.template, 1.5 h), 13-16 as an array
# (sponge_test_wind.pbs.template, 1 h), both on develop; then the animations on
# a CPU node (vis_east_bc.pbs.template, afterany on both). Run from the repo
# root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/sponge_test
r12=$(qsub "$d/sponge_test_nostrip.pbs.template"); echo "queued ${r12}  run 12 (no strip)"
rw=$(qsub "$d/sponge_test_wind.pbs.template");     echo "queued ${rw}  runs 13-16 (wind)"
vid=$(qsub -W depend=afterany:${r12}:${rw} "$d/vis_east_bc.pbs.template")
echo "queued ${vid}  (vis_east_bc.pbs.template), held until all runs finish"
echo "Logs: out/sweep/sponge_test/sponge_test_12.log .. _16.log, vis_<label>.log; animations in animations/"
