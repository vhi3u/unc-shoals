#!/bin/bash
# submit_shoal_ds.sh -- a Diamond Shoals-sized shoal on a straight coast
# (params_shoal_ds.toml, one run), then its animation on a CPU node.
#
#   bash src/sweep/submit_shoal_ds.sh
#
# Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/shoal_ds
rid=$(qsub "$d/submit_shoal_ds_derecho.pbs.template"); echo "queued ${rid}  SD_L17_brk20_v010 (5 h)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_shoal_ds.pbs.template")
echo "queued ${vid}  (vis_shoal_ds.pbs.template), held until the run finishes"
echo "Check: qstat -u \$USER. Log: out/sweep/shoal_ds/shoal_ds_1.log; output sweep_output/shoal_ds/"
