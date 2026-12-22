#!/bin/bash
# submit_shelf_ref_sweep.sh -- the paper sweep (params_shelf_ref.toml), 250 m,
# 80 d, into sweep_output/paper_sweep_main/, then the animations:
#   runs  2-5   the reference with Zs -10, -15 m or L_s 30, 20 km
#   runs 15-18  the reference with wind +0.02, -0.02 N/m^2 or v0 0.15, 0.20 m/s
# The reference itself is run 11 (sweep_output/shelf_ref/, 100 d; its first 80
# days are an 80-day run 1).
#
#   bash src/sweep/submit_shelf_ref_sweep.sh
#
# Two arrays on develop (shelf_ref_sweep / shelf_ref_forcing .pbs.template, 4 h
# each), then the animations on CPU nodes (vis_shelf_ref_sweep / vis_shelf_ref_forcing,
# afterany). Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
for set in sweep forcing; do
    rid=$(qsub "$d/shelf_ref_${set}.pbs.template"); echo "queued ${rid}  (shelf_ref_${set}.pbs.template)"
    vid=$(qsub -W depend=afterany:${rid} "$d/vis_shelf_ref_${set}.pbs.template")
    echo "queued ${vid}  (vis_shelf_ref_${set}.pbs.template), held until those runs finish"
done
echo "Logs: out/sweep/paper_sweep_main/shelf_ref_sweep_<N>.log (N = 2-5, 15-18), vis_<label>.log; output sweep_output/paper_sweep_main/"
