#!/bin/bash
# submit_paper_sweep_main_east.sh -- paper_sweep_main runs 26-29 (params_paper_sweep_main.toml),
# a TEST of the east boundary (oblique radiation vs a wall with a relaxation band), Wm03 and Wp03,
# 40 d, 250 m, then one job animating them once all have finished.
#
#   bash src/sweep/submit_paper_sweep_main_east.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_sweep_main_east.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of four (paper_sweep_main_east.pbs.template, 4 h each), the
# animations on 4 cores (vis_paper_sweep_main_east.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_east.pbs.template"); echo "queued ${rid}  runs 26-29 (paper_sweep_main_east)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main_east.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main_east.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_26.log .. _29.log, vis_<label>.log"
