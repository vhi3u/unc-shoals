#!/bin/bash
# submit_sponge_visc.sh -- sponge_test runs 8-9 (the viscous east strip), then
# their animations.
#
#   bash src/sweep/submit_sponge_visc.sh
#
# The runs on develop (sponge_test_visc.pbs.template, array 8-9, 1.5 h), then
# the animations on a CPU node (vis_sponge_visc.pbs.template, afterany on the
# array). Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/sponge_test
rid=$(qsub "$d/sponge_test_visc.pbs.template"); echo "queued ${rid}  runs 8-9"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_sponge_visc.pbs.template")
echo "queued ${vid}  (vis_sponge_visc.pbs.template), held until both runs finish"
echo "Logs: out/sweep/sponge_test/sponge_test_8.log, _9.log, vis_<label>.log; animations in animations/"
