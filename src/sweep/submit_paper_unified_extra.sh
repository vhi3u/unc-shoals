#!/bin/bash
# submit_paper_unified_extra.sh -- paper_unified runs 18-23 (params_paper_unified.toml): weak winds (18-21)
# and Diamond Shoals (22-23), 250 m, 80 d, into sweep_output/paper_unified/, then their animations.
#
#   bash src/sweep/submit_paper_unified_extra.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_unified_extra.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of 6 (paper_unified_extra.pbs.template, 4 h each), the animations
# on 6 cores (vis_paper_unified_extra.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_unified
rid=$(qsub "$d/paper_unified_extra.pbs.template"); echo "queued ${rid}  runs 18-23 (paper_unified_extra)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_unified_extra.pbs.template")
echo "queued ${vid}  (vis_paper_unified_extra.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_unified/paper_unified_18.log .. _23.log, vis_<label>.log; output sweep_output/paper_unified/"
