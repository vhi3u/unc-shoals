#!/bin/bash
# paper_env.sh -- sourced by the run_pf_*.sh scripts. Not run on its own.
#
# Sets CLUSTER (first argument of the calling script, default paper_sweep_main),
# OUTDIR=plots/<cluster> and LOGDIR=plots/<cluster>/logs, loads MATLAB
# (tools/load_matlab.sh), and defines
#     pf_run <name> "<matlab call>"
# which runs the call in MATLAB from tools/ with cmocean, pmkmp, GSW and
# tools/paper on the path, and logs to LOGDIR/<name>.log (also shown on screen).
# Returns MATLAB's exit status, so a failed figure is reported as failed.
# REFRESH=1 in the environment rebuilds the per-run cache (sweep_output/../paper_cache);
# PF_ROOT=<dir> reads sweep_output from <dir> instead of Derecho scratch.
# PF_SPAN="<from> <to>" (days) averages over that span; output in plots/<cluster>/span<from>-<to>.
CLUSTER="${1:-paper_sweep_main}"
PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLDIR="$(dirname "$PAPER_DIR")"
REPO="$(dirname "$TOOLDIR")"
# PF_SPAN="20 50": average over those days instead of the default 50-80; the
# figures then go to plots/<cluster>/span20-50, beside the default ones.
OUTDIR="${REPO}/plots/${CLUSTER}"
if [ -n "${PF_SPAN:-}" ]; then
    read -r PF_S0 PF_S1 <<< "${PF_SPAN}"
    OUTDIR="${OUTDIR}/span${PF_S0}-${PF_S1}"
fi
LOGDIR="${OUTDIR}/logs"
mkdir -p "$LOGDIR"
if [ -z "${PF_MATLAB_LOADED:-}" ]; then
    source "${TOOLDIR}/load_matlab.sh" analysis || return 1 2>/dev/null || exit 1
    export PF_MATLAB_LOADED=1
fi
PF_OPTS="'cluster', '${CLUSTER}'"
[ "${REFRESH:-0}" = 1 ] && PF_OPTS="${PF_OPTS}, 'refresh', true"
[ "${PF_PDF:-0}" = 0 ] && PF_OPTS="${PF_OPTS}, 'pdf', false"     # PNG only by default; PF_PDF=1 also writes PDFs
[ -n "${PF_ROOT:-}" ] && PF_OPTS="${PF_OPTS}, 'root', '${PF_ROOT}'"
[ -n "${PF_SPAN:-}" ] && PF_OPTS="${PF_OPTS}, 'span', [${PF_S0} ${PF_S1}], 'outdir', '${OUTDIR}'"

# PF_XMAX=100: maps out to x = 100 km (default by cluster, ps_config.m)
[ -n "${PF_XMAX:-}" ] && PF_OPTS="${PF_OPTS}, 'Xmax', ${PF_XMAX}"

pf_run() {
    local name="$1" call="$2" log="${LOGDIR}/$1.log"
    echo "=== ${name} (${CLUSTER}) $(date) ===" | tee "$log"
    ( cd "$TOOLDIR" && matlab -nodisplay -nosplash -batch "\
        addpath(genpath('gsw_matlab_v3_06_16')); addpath(genpath('cmocean')); addpath(genpath('pmkmp')); \
        addpath('paper'); ${call}" ) 2>&1 | tee -a "$log"
    local st=${PIPESTATUS[0]}
    if [ "$st" -eq 0 ]; then echo "=== ${name}: done -> ${OUTDIR}/" | tee -a "$log"
    else echo "=== ${name}: FAILED (exit ${st}), see ${log}" | tee -a "$log"; fi
    return "$st"
}
