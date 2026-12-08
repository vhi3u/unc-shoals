#!/bin/bash
# submit_preprod_test1_bathy.sh -- the whole preprod_test1_bathy sweep, then its animations.
#
#   bash src/sweep/submit_preprod_test1_bathy.sh          develop queue: 3 jobs, runs 1-2, 3-4, 5-6
#   bash src/sweep/submit_preprod_test1_bathy.sh main     main queue: 1 job, runs 1-6
#
# Each run template is submitted with plain qsub. Then the animation job
# (vis_preprod_test1_bathy.pbs.template, a CPU node) is queued with
# -W depend=afterany on every run job: PBS holds it until all of them have
# finished, whether or not they succeeded, and it then draws every run that
# has output. Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
if [ "${1:-develop}" = "main" ]; then
    templates="$d/submit_preprod_test1_bathy_derecho.pbs.template"
else
    templates="$d/submit_preprod_test1_bathy_1_derecho.pbs.template $d/submit_preprod_test1_bathy_2_derecho.pbs.template $d/submit_preprod_test1_bathy_3_derecho.pbs.template"
fi
deps=""
for t in $templates; do
    jid=$(qsub "$t")
    echo "queued ${jid}  ($(basename "$t"))"
    deps="${deps}:${jid}"
done
vid=$(qsub -W depend=afterany${deps} "$d/vis_preprod_test1_bathy.pbs.template")
echo "queued ${vid}  (vis_preprod_test1_bathy.pbs.template, held until${deps//:/ } finish)"
echo "Check: qstat -u \$USER   (the animation job shows H, held, until then)"
