#!/bin/bash
# submit_preprod_test1_kappa.sh -- the kappa4 = 0 test (params_preprod_test1_kappa.toml), then its animations.
#
#   bash src/sweep/submit_preprod_test1_kappa.sh
#
# Both runs as one develop array (submit_preprod_test1_kappa_derecho.pbs.template,
# -J 1-2), then the animation job (vis_preprod_test1_kappa.pbs.template, a CPU
# node) held, afterany, until the array is done. Plain qsub templates. Run from
# the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
rid=$(qsub "$d/submit_preprod_test1_kappa_derecho.pbs.template")
echo "queued ${rid}  runs 1-2 (PT1K_Zs0_L10, PT1K_cape)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_preprod_test1_kappa.pbs.template")
echo "queued ${vid}  (vis_preprod_test1_kappa.pbs.template), held until ${rid} finishes"
echo "Check: qstat -u \$USER   (held jobs show H)"
