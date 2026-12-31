#!/bin/bash
# run_paper_figs.sh -- every paper figure, one after another, into plots/<cluster>/.
#
#   bash tools/paper/run_paper_figs.sh [cluster]          (default paper_unified; the earlier tables:
#                                                         paper_sweep_main, and the old PS_* sweeps
#                                                         paper_sweep, paper_sweep2)
#   REFRESH=1 bash tools/paper/run_paper_figs.sh          rebuild the cached run fields
#   PF_SPAN="50 80" bash tools/paper/run_paper_figs.sh    time means over other days (default 50-80),
#                                                         into plots/<cluster>/span<from>-<to>/
#   PF_PDF=1 bash tools/paper/run_paper_figs.sh           PDFs as well as PNGs
#
# Runs each tools/paper/run_pf_*.sh in the order below, each in its own MATLAB
# session with its own log (plots/<cluster>/logs/<name>.log), and carries on
# past a failed figure. Ends with a summary; the suite's own log is
# plots/<cluster>/logs/run_paper_figs.log. To redo one figure, run its script:
#   bash tools/paper/run_pf_<name>.sh [cluster]
# The first figure to need a run reads its time_avg_3d windows once into
# sweep_output/../paper_cache/<cluster>/span<from>-<to>/<run>.mat; later figures
# reuse it (rebuilt only if the model output is newer).
#
# paper_unified (params_paper_unified.toml: the reference, Z_s, L_s, v0 and the winds
# -0.03 .. +0.03, every run in one configuration; paper_sweep_main takes the same list),
# in the order of the results. Every map shows the same window, x 0-80 km (to the east
# band, ps_config Xmax) by y between the strips, and every snapshot the same day (the
# span's end, day 80). The wind figures take the table's winds by sign (upwelling and
# downwelling: the reference, then |tau| 0.01, 0.02, 0.03), the condensed figure the reference with the |tau| = 0.01 pair, and
# the sections the reference with the |tau| = 0.02 pair: the setup (bathymetry, a reference snapshot,
# its circulation), Q_off and EKE across the sweeps, their maps, then the
# energetics (sections with C_BT, C_BC; where C_BC and C_BT
# feed the eddies, the reference and across the sweeps) and the wind runs'
# surface vorticity, then their surface temperature.
# Left out there (own scripts): pf_energy_cycle, pf_surface_eke_log (not in the
# paper), pf_theory, pf_scalings, pf_friction (they need the no-shoal
# twins and the roughness runs of the old sweeps), and the exploration tools
# pf_transport_res, pf_ratio_window (run their own scripts).
if [ "${1:-paper_unified}" = paper_sweep ] || [ "${1:-}" = paper_sweep2 ]; then
    # the old PS_* sweeps, as before. pf_vorticity_downwelling is out of paper_sweep
    # (east-boundary front, 2026-12-13); pf_bathymetry, pf_plan_view, pf_upwelling left out.
    FIGS=(pf_reference_still pf_streamfunction pf_cross_shelf_u pf_transport_eke
          pf_vorticity_upwelling pf_surface_eke pf_surface_eke_log
          pf_sections_energy pf_theory pf_scalings pf_friction)
else
    FIGS=(pf_bathymetry_sweep pf_reference_still pf_streamfunction
          pf_transport_eke pf_cross_shelf_u pf_surface_eke
          pf_sections_energy pf_sections_energy_v0 pf_conversion_overlap pf_conversion_sweep pf_pv_3d
          pf_vorticity_upwelling pf_vorticity_downwelling pf_vorticity_condensed pf_vorticity_v0
          pf_temperature_upwelling pf_temperature_downwelling)
fi
CLUSTER="${1:-paper_unified}"
# paper_sweep2: the downwelling runs are good again (fixed east boundary)
if [ "$CLUSTER" = paper_sweep2 ]; then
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
