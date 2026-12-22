#!/bin/bash
# submit_paper_sweep_main.sh -- paper_sweep_main runs 2-9 (params_paper_sweep_main.toml),
# 250 m, 80 d, into sweep_output/paper_sweep_main/, then one job animating the
# last 30 days of each, once all of them have finished.
# Run 1, the reference, is already there (a copy of shelf_ref run 11).
#
#   bash src/sweep/submit_paper_sweep_main.sh
#
# The runs as an array on develop (paper_sweep_main.pbs.template, 4 h each), then
# the animations on one CPU node (vis_paper_sweep_main.pbs.template, 2 h, afterany
# on the whole array).
# Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main.pbs.template"); echo "queued ${rid}  paper_sweep_main runs 2-9"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main.pbs.template), held until all the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_2.log .. _9.log, vis_<label>.log; output sweep_output/paper_sweep_main/"
