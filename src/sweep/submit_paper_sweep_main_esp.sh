#!/bin/bash
# submit_paper_sweep_main_esp.sh -- paper_sweep_main runs 17-18 (params_paper_sweep_main.toml),
# a TEST: runs 14 and 15 (wind -0.03, +0.03 N/m^2, north T, S relaxation off) with the
# viscous east strip (10 km, 20 m^2/s), 250 m, 80 d, then one job animating them once
# both have finished.
#
#   bash src/sweep/submit_paper_sweep_main_esp.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_sweep_main_esp.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of two (paper_sweep_main_esp.pbs.template, 4 h each), the
# animations on 2 cores (vis_paper_sweep_main_esp.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_esp.pbs.template"); echo "queued ${rid}  runs 17-18 (paper_sweep_main_esp)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main_esp.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main_esp.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_17.log, _18.log, vis_<label>.log"
