#!/bin/bash
# run_paper_figs.sh -- every paper figure, one after another, into plots/<cluster>/.
#
#   bash tools/paper/run_paper_figs.sh [cluster]          (default paper_sweep; the redone sweep: paper_sweep2)
#   REFRESH=1 bash tools/paper/run_paper_figs.sh          rebuild the cached run fields
#   PF_SPAN="45 50" bash tools/paper/run_paper_figs.sh    time means over days 45-50 (the last
#                                                         5-day window), into plots/<cluster>/span45-50/
#
# Runs each tools/paper/run_pf_*.sh in the order below, each in its own MATLAB
# session with its own log (plots/<cluster>/logs/<name>.log), and carries on
# past a failed figure. Ends with a summary; the suite's own log is
# plots/<cluster>/logs/run_paper_figs.log. To redo one figure, run its script:
#   bash tools/paper/run_pf_<name>.sh [cluster]
# The first figure to need a run reads its time_avg_3d windows once into
# sweep_output/../paper_cache/<cluster>/span<from>-<to>/<run>.mat; later figures reuse it (rebuilt only if the
# model output is newer). The first pass over all 28 runs takes a while.
# To add or reorder figures: edit FIGS. pf_vorticity_downwelling is out until
# the downwelling runs are redone (east-boundary front, 2026-12-13).
# Left out (2026-12-13): pf_bathymetry and pf_plan_view (done; run their own
# scripts if the bottom changes) and pf_upwelling (not used in the paper).
FIGS=(pf_reference_still pf_streamfunction pf_cross_shelf_u pf_transport_eke
      pf_vorticity_upwelling pf_surface_eke pf_surface_eke_log
      pf_sections_energy pf_energy_maps pf_theory pf_scalings pf_friction)
CLUSTER="${1:-paper_sweep}"
# paper_sweep2 on: the downwelling runs are good again (fixed east boundary)
if [ "$CLUSTER" != paper_sweep ]; then
    F2=(); for f in "${FIGS[@]}"; do F2+=("$f"); [ "$f" = pf_vorticity_upwelling ] && F2+=(pf_vorticity_downwelling); done
    FIGS=("${F2[@]}")
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGDIR="$(dirname "$(dirname "$HERE")")/plots/${CLUSTER}"
if [ -n "${PF_SPAN:-}" ]; then read -r S0 S1 <<< "${PF_SPAN}"; LOGDIR="${LOGDIR}/span${S0}-${S1}"; fi
LOGDIR="${LOGDIR}/logs"
mkdir -p "$LOGDIR"
{
echo "run_paper_figs: ${#FIGS[@]} figures for ${CLUSTER} on $(hostname) at $(date)"
ok=(); bad=()
for f in "${FIGS[@]}"; do
    if bash "${HERE}/run_${f}.sh" "$CLUSTER" > /dev/null 2>&1; then ok+=("$f"); echo "ok      $f"
    else bad+=("$f"); echo "FAILED  $f   (${LOGDIR}/${f}.log)"; fi
done
echo "run_paper_figs: ${#ok[@]} ok, ${#bad[@]} failed, $(date). Figures in $(dirname "$LOGDIR")/"
for f in "${bad[@]}"; do echo "  rerun: ${PF_SPAN:+PF_SPAN=\"${PF_SPAN}\" }bash tools/paper/run_${f}.sh ${CLUSTER}"; done
} 2>&1 | tee "${LOGDIR}/run_paper_figs.log"
