#!/bin/bash
# submit_paper_sweep_main_ly200_80d.sh -- paper_sweep_main runs 32-33 (params_paper_sweep_main.toml),
# runs 30-31 for 80 d: a TEST of the domain for the rerun (Ly 200 km, shoal at y0 = 100 km, east wall and band, flow_strips,
# wind_exterior), no wind and wind -0.05 N/m^2, 80 d, 250 m, then one job animating them.
#
#   bash src/sweep/submit_paper_sweep_main_ly200_80d.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_sweep_main_ly200_80d.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of two (paper_sweep_main_ly200_80d.pbs.template, 8 h each), the
# animations on 2 cores (vis_paper_sweep_main_ly200_80d.pbs.template, afterany).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_ly200_80d.pbs.template"); echo "queued ${rid}  runs 32-33 (paper_sweep_main_ly200_80d)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_paper_sweep_main_ly200_80d.pbs.template")
echo "queued ${vid}  (vis_paper_sweep_main_ly200_80d.pbs.template), held until the runs finish"
echo "Logs: out/sweep/paper_sweep_main/paper_sweep_main_32.log, _33.log, vis_<label>.log"
