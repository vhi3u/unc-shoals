#!/bin/bash
# submit_interior_front.sh -- the two exploratory inshore-front runs (params_interior_front.toml), then its animations.
#
#   bash src/sweep/submit_interior_front.sh
#
# Both runs as one develop array (submit_interior_front_derecho.pbs.template,
# -J 1-2), then the animation job (vis_interior_front.pbs.template, a CPU
# node) held, afterany, until the array is done. Plain qsub templates. Run from
# the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
rid=$(qsub "$d/submit_interior_front_derecho.pbs.template")
echo "queued ${rid}  runs 1-2 (IF_ideal_Zs0_L10, IF_b1_Zs0_L10)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_interior_front.pbs.template")
echo "queued ${vid}  (vis_interior_front.pbs.template), held until ${rid} finishes"
echo "Check: qstat -u \$USER   (held jobs show H)"
