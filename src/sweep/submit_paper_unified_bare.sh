#!/bin/bash
# submit_paper_unified_bare.sh -- paper_unified runs 15-17 (params_paper_unified.toml), the bare shelf
# under wind -0.02, +0.02, +0.03, 250 m, 80 d, into sweep_output/paper_unified/, then their animations.
#
#   bash src/sweep/submit_paper_unified_bare.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_unified_bare.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of 3 (paper_unified_bare.pbs.template, 4 h each), the animations
# on 3 cores (vis_paper_unified_bare.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_unified
rid=$(qsub "$d/paper_unified_bare.pbs.template"); echo "queued ${rid}  runs 15-17 (paper_unified_bare)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_unified_bare.pbs.template")
echo "queued ${vid}  (vis_paper_unified_bare.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_unified/paper_unified_15.log .. _17.log, vis_<label>.log; output sweep_output/paper_unified/"
