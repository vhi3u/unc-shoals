#!/bin/bash
# submit_paper_sweep_main.sh -- paper_sweep_main runs 2-9 (params_paper_sweep_main.toml),
# 250 m, 80 d, into sweep_output/paper_sweep_main/, then one job animating the
# last 30 days of each, once all of them have finished.
# Run 1, the reference, is already there (a copy of shelf_ref run 11).
#
#   bash src/sweep/submit_paper_sweep_main.sh
#
# develop refuses large arrays, so the runs go as two arrays of four (4 h each):
#   paper_sweep_main_bathy.pbs.template     runs 2-5  (Zs, L_s)
#   paper_sweep_main_forcing.pbs.template   runs 6-9  (wind, v0)
# If develop refuses the second while the first is queued, it is held until
# the first has finished. Then the animations, 8 cores on develop
# (vis_paper_sweep_main.pbs.template, 2 h, afterany on both arrays).
# Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
a=$(qsub "$d/paper_sweep_main_bathy.pbs.template"); echo "queued ${a}  runs 2-5 (paper_sweep_main_bathy)"
if b=$(qsub "$d/paper_sweep_main_forcing.pbs.template"); then
    echo "queued ${b}  runs 6-9 (paper_sweep_main_forcing)"
else
    b=$(qsub -W depend=afterany:${a} "$d/paper_sweep_main_forcing.pbs.template")
    echo "queued ${b}  runs 6-9 (paper_sweep_main_forcing), held until runs 2-5 finish"
fi
v=$(qsub -W depend=afterany:${a}:${b} "$d/vis_paper_sweep_main.pbs.template")
echo "queued ${v}  (vis_paper_sweep_main.pbs.template), held until all the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_2.log .. _9.log, vis_<label>.log; output sweep_output/paper_sweep_main/"
