#!/bin/bash
# submit_paper_sweep_main_obc.sh -- paper_sweep_main runs 19-22 (params_paper_sweep_main.toml),
# a TEST: the open boundaries under wind, runs 15 and 14 (wind +0.03, -0.03 N/m^2), 40 d, with
# wind_exterior (19, 21) or free_east_north (20, 22), 250 m, then one job animating them once
# all have finished.
#
#   bash src/sweep/submit_paper_sweep_main_obc.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_sweep_main_obc.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of four (paper_sweep_main_obc.pbs.template, 3 h each), the
# animations on 4 cores (vis_paper_sweep_main_obc.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_obc.pbs.template"); echo "queued ${rid}  runs 19-22 (paper_sweep_main_obc)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main_obc.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main_obc.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_19.log .. _22.log, vis_<label>.log"
