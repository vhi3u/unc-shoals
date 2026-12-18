#!/bin/bash
# submit_oldshelf.sh -- sponge_test runs 20-21 (the old reference domain and
# shelf with the new shoal; 40 km strip or zero-gradient east), then their animations.
#
#   bash src/sweep/submit_oldshelf.sh
#
# 20-21 as an array on develop (sponge_test_oldshelf.pbs.template, 2.5 h), then
# the animations on a CPU node (vis_oldshelf.pbs.template, afterany). Run from
# the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/sponge_test
rg=$(qsub "$d/sponge_test_oldshelf.pbs.template"); echo "queued ${rg}  runs 20-21 (old shelf)"
vid=$(qsub -W depend=afterany:${rg} "$d/vis_oldshelf.pbs.template")
echo "queued ${vid}  (vis_oldshelf.pbs.template), held until the runs finish"
echo "Logs: out/sweep/sponge_test/sponge_test_20.log, _21.log, vis_<label>.log; animations in animations/"
