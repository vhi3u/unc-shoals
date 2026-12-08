#!/bin/bash
# submit_preprod_test1_bathy.sh -- run 1 first; the rest of the sweep only if it succeeds; then the animations.
#
#   bash src/sweep/submit_preprod_test1_bathy.sh          develop: run 1, then 2-3, 4-5, 6
#   bash src/sweep/submit_preprod_test1_bathy.sh main     run 1 on develop, then 2-6 on main
#
# Run 1 (PT1B_Zs0_L20, the Diamond-like shoal) goes first, alone. The other run
# jobs are queued with -W depend=afterok on it: PBS holds them until run 1
# exits 0 and deletes them if it fails (the templates run under set -eo
# pipefail, so a crash or NaN stop is a nonzero exit). The animation job
# (vis_preprod_test1_bathy.pbs.template, a CPU node) waits, afterany, for every
# run job. All templates are plain qsub. Run from the repo root on a Derecho
# login node.
#
# If run 1 fails, PBS deletes the held run jobs; check that the animation job
# went with them (qstat -u $USER) and qdel it if not.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
first=$(qsub "$d/submit_preprod_test1_bathy_1_derecho.pbs.template")
echo "queued ${first}  run 1 (PT1B_Zs0_L20), first"
if [ "${1:-develop}" = "main" ]; then
    rest="$d/submit_preprod_test1_bathy_derecho.pbs.template"
else
    rest="$d/submit_preprod_test1_bathy_2_derecho.pbs.template $d/submit_preprod_test1_bathy_3_derecho.pbs.template $d/submit_preprod_test1_bathy_4_derecho.pbs.template"
fi
deps=":${first}"
for t in $rest; do
    jid=$(qsub -W depend=afterok:${first} "$t")
    echo "queued ${jid}  ($(basename "$t")), held until ${first} succeeds"
    deps="${deps}:${jid}"
done
vid=$(qsub -W depend=afterany${deps} "$d/vis_preprod_test1_bathy.pbs.template")
echo "queued ${vid}  (vis_preprod_test1_bathy.pbs.template), held until all run jobs finish"
echo "Check: qstat -u \$USER   (held jobs show H)"
