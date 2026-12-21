#!/bin/bash
# submit_shelf_ref_sweep.sh -- shelf_ref runs 2-5 (params_shelf_ref.toml: the
# reference with Zs -10, -15 m or L_s 30, 20 km), then their animations.
#
#   bash src/sweep/submit_shelf_ref_sweep.sh
#
# The runs as an array on develop (shelf_ref_sweep.pbs.template, 2 h each), then
# the animations on CPU nodes (vis_shelf_ref_sweep.pbs.template, afterany).
# Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/shelf_ref
rid=$(qsub "$d/shelf_ref_sweep.pbs.template"); echo "queued ${rid}  shelf_ref runs 2-5"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_shelf_ref_sweep.pbs.template")
echo "queued ${vid}  (vis_shelf_ref_sweep.pbs.template), held until the runs finish"
echo "Logs: out/sweep/shelf_ref/shelf_ref_sweep_2.log .. _5.log, vis_<label>.log; output sweep_output/shelf_ref/"
