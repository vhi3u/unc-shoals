#!/bin/bash
# submit_paper_unified.sh -- paper_unified runs 1-14 (params_paper_unified.toml), 250 m, 80 d,
# into sweep_output/paper_unified/, then one job animating the last 30 days of each.
#
#   bash src/sweep/submit_paper_unified.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_unified.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of 14 (paper_unified.pbs.template, 4 h each), the animations
# on 7 cores (vis_paper_unified.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_unified
rid=$(qsub "$d/paper_unified.pbs.template"); echo "queued ${rid}  runs 1-14 (paper_unified)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_unified.pbs.template")
echo "queued ${vid}  (vis_paper_unified.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_unified/paper_unified_<N>.log, vis_<label>.log; output sweep_output/paper_unified/"
