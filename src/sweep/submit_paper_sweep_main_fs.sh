#!/bin/bash
# submit_paper_sweep_main_fs.sh -- paper_sweep_main runs 23-25 (params_paper_sweep_main.toml),
# a TEST: run 21 (wind_exterior) with flow_strips, wind -0.03, -0.02, -0.01 N/m^2, 40 d, 250 m,
# then one job animating them once all have finished.
#
#   bash src/sweep/submit_paper_sweep_main_fs.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_sweep_main_fs.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of three (paper_sweep_main_fs.pbs.template, 3 h each), the
# animations on 3 cores (vis_paper_sweep_main_fs.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_fs.pbs.template"); echo "queued ${rid}  runs 23-25 (paper_sweep_main_fs)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main_fs.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main_fs.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_23.log .. _25.log, vis_<label>.log"
