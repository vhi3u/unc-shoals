#!/bin/bash
# submit_wind_experiments.sh -- wind_experiments runs 2-7 (params_wind_experiments.toml): weak winds (2-5) and
# Diamond Shoals (6-7), 250 m, 80 d, into sweep_output/wind_experiments/, then their animations.
#
#   bash src/sweep/submit_wind_experiments.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_wind_experiments.sh    (the SLURM cluster, after tools/make_slurm.sh)
#
# The runs as one array of 6 (wind_experiments.pbs.template, 4 h each), the animations on 6 cores
# (vis_wind_experiments.pbs.template, afterany). Run 1, the reference, is paper_unified's (linked in by the vis job).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/wind_experiments
rid=$(qsub "$d/wind_experiments.pbs.template"); echo "queued ${rid}  runs 2-7 (wind_experiments)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_wind_experiments.pbs.template")
echo "queued ${vid}  (vis_wind_experiments.pbs.template), held until the runs finish"
echo "Logs: out/sweep/wind_experiments/wind_experiments_2.log .. _7.log, vis_<label>.log; output sweep_output/wind_experiments/"
