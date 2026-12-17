#!/bin/bash
# submit_sponge_yweak.sh -- sponge_test runs 10-11 (weaker south and north
# strips; 11 also a 1/1 d east strip), then their animations.
#
#   bash src/sweep/submit_sponge_yweak.sh
#
# The runs on develop (sponge_test_yweak.pbs.template, array 10-11, 1.5 h), then
# the animations on a CPU node (vis_sponge_yweak.pbs.template, afterany on the
# array). Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/sponge_test
rid=$(qsub "$d/sponge_test_yweak.pbs.template"); echo "queued ${rid}  runs 10-11"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_sponge_yweak.pbs.template")
echo "queued ${vid}  (vis_sponge_yweak.pbs.template), held until both runs finish"
echo "Logs: out/sweep/sponge_test/sponge_test_10.log, _11.log, vis_<label>.log; animations in animations/"
