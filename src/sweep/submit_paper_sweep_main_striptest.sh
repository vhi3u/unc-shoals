#!/bin/bash
# submit_paper_sweep_main_striptest.sh -- paper_sweep_main runs 14-15 (params_paper_sweep_main.toml),
# a TEST: runs 10 and 13 (wind -0.03, +0.03 N/m^2) with the north T, S relaxation off,
# 250 m, 80 d, then one job animating them once both have finished.
#
#   bash src/sweep/submit_paper_sweep_main_striptest.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_sweep_main_striptest.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of two (paper_sweep_main_striptest.pbs.template, 4 h each), the
# animations on 2 cores (vis_paper_sweep_main_striptest.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_striptest.pbs.template"); echo "queued ${rid}  runs 14-15 (paper_sweep_main_striptest)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main_striptest.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main_striptest.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_14.log, _15.log, vis_<label>.log"
