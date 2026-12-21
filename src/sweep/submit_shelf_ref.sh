#!/bin/bash
# submit_shelf_ref.sh -- the shelf_ref reference run (params_shelf_ref.toml,
# SH_ramp10_Zs5_Ls40_dx500_nu0), then its animation.
#
#   bash src/sweep/submit_shelf_ref.sh
#
# The run on develop (shelf_ref.pbs.template, 2 h), then the animation on a
# CPU node (vis_shelf_ref.pbs.template, afterany). Run from the repo root on a
# Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/shelf_ref
rid=$(qsub "$d/shelf_ref.pbs.template"); echo "queued ${rid}  SH_ramp10_Zs5_Ls40_dx500_nu0"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_shelf_ref.pbs.template")
echo "queued ${vid}  (vis_shelf_ref.pbs.template), held until the run finishes"
echo "Logs: out/sweep/shelf_ref/shelf_ref_1.log, vis_SH_ramp10_Zs5_Ls40_dx500_nu0.log; output sweep_output/shelf_ref/"
