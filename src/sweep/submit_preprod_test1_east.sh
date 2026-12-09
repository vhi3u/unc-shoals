#!/bin/bash
# submit_preprod_test1_east.sh -- the no-strip east boundary test (params_preprod_test1_east.toml), then its animations.
#
#   bash src/sweep/submit_preprod_test1_east.sh
#
# Both runs as one develop array (submit_preprod_test1_east_derecho.pbs.template,
# -J 1-2), then the animation job (vis_preprod_test1_east.pbs.template, a CPU
# node) held, afterany, until the array is done. Plain qsub templates. Run from
# the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
rid=$(qsub "$d/submit_preprod_test1_east_derecho.pbs.template")
echo "queued ${rid}  runs 1-2 (PT1E_Zs0_L10, PT1E_cape)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_preprod_test1_east.pbs.template")
echo "queued ${vid}  (vis_preprod_test1_east.pbs.template), held until ${rid} finishes"
echo "Check: qstat -u \$USER   (held jobs show H)"
