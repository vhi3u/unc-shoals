#!/bin/bash
# submit_paper_sweep_main_wind.sh -- paper_sweep_main runs 10-13 (params_paper_sweep_main.toml):
# wind -0.03, -0.01, +0.01, +0.03 N/m^2, 250 m, 80 d, into sweep_output/paper_sweep_main/,
# then one job animating the last 30 days of each once all four have finished.
#
#   bash src/sweep/submit_paper_sweep_main_wind.sh
#
# The runs as one array of four on develop (paper_sweep_main_wind.pbs.template, 4 h
# each), the animations on 4 cores on develop (vis_paper_sweep_main_wind.pbs.template,
# afterany). Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_wind.pbs.template"); echo "queued ${rid}  runs 10-13 (paper_sweep_main_wind)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main_wind.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main_wind.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_10.log .. _13.log, vis_<label>.log"
