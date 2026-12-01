#!/bin/bash
# organize_sweep.sh -- file finished sweep runs into their cluster folders.
#
# Since 2026-12-01 the driver writes sweep_output/<cluster>/sweep_NNN_<label>/
# and the templates log to out/sweep/<cluster>/, the cluster being the params
# table's name without params_ and .toml. Runs from before that sit flat in
# sweep_output/ and out/sweep/, with empty PBS files in the repository root.
# This moves them, per params table:
#   sweep_output/sweep_NNN_<label>/   -> sweep_output/<cluster>/
#   out/sweep/<job>_<i>.log           -> out/sweep/<cluster>/      (<job>: the template's #PBS -N)
#   out/sweep/<job>.o<id>.<i>, and the same in the repository root:
#                                        deleted if empty, else -> out/sweep/<cluster>/
# where i runs over the table's [[runs]]. Anything already in place is left.
#
# Usage (from the repository root; a dry run unless --go):
#   ./tools/organize_sweep.sh params_gs_distance.toml [params_gulf_stream.toml ...]
#   ./tools/organize_sweep.sh --go params_gs_distance.toml
#   ./tools/organize_sweep.sh --all          every params table a Derecho template uses
# Override the cluster name for one table with CLUSTER=<name> (one table only).
#
# The analysis tools find runs at any depth (labels are searched for under
# sweep_output), so they work the same before and after.

set -u
GO=0; ALL=0; TABLES=()
for a in "$@"; do
    case "$a" in
        --go) GO=1 ;;
        --all) ALL=1 ;;
        *) TABLES+=("$a") ;;
    esac
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
SCRATCH="${SWEEP_OUTPUT:-/glade/derecho/scratch/nguyen/unc-shoals/sweep_output}"
[ -d "$SCRATCH" ] || SCRATCH="${ROOT}/sweep_output"

if [ "$ALL" = 1 ]; then
    for t in src/sweep/submit_*_derecho.pbs.template; do
        p=$(sed -n 's/^export SWEEP_PARAMS="\{0,1\}\([^" ]*\)"\{0,1\}.*/\1/p' "$t" | head -1)
        [ -n "$p" ] && TABLES+=("$p")
    done
fi
[ ${#TABLES[@]} -gt 0 ] || { sed -n '2,22p' "$0"; exit 1; }
if [ -n "${CLUSTER:-}" ] && [ ${#TABLES[@]} -gt 1 ]; then
    echo "CLUSTER= names one cluster: give one table with it." >&2; exit 1
fi

do_() {   # print, and run if --go
    echo "    $*"
    [ "$GO" = 1 ] && "$@"
}

for params in "${TABLES[@]}"; do
    params="$(basename "$params")"
    toml="src/sweep/${params}"
    [ -f "$toml" ] || { echo "skip ${params}: no ${toml}"; continue; }
    stem="${params#params_}"; stem="${stem%.toml}"
    cluster="${CLUSTER:-$stem}"
    # the job name of the template that runs this table (for its log and PBS files)
    tmpl=$(grep -l "SWEEP_PARAMS=\"\{0,1\}${params}" src/sweep/submit_*_derecho.pbs.template 2>/dev/null | head -1)
    job=""
    [ -n "$tmpl" ] && job=$(sed -n 's/^#PBS -N \([^ ]*\).*/\1/p' "$tmpl" | head -1)
    echo "== ${params} -> cluster ${cluster}${job:+ (job ${job})}"

    i=0
    while IFS= read -r label; do
        i=$((i + 1))
        run="sweep_$(printf '%03d' "$i")_${label}"
        if [ -d "${SCRATCH}/${run}" ]; then
            if [ -e "${SCRATCH}/${cluster}/${run}" ]; then
                echo "  ! ${run} is both flat and in ${cluster}/: left alone, sort it by hand"
            else
                [ -d "${SCRATCH}/${cluster}" ] || do_ mkdir -p "${SCRATCH}/${cluster}"
                do_ mv "${SCRATCH}/${run}" "${SCRATCH}/${cluster}/"
            fi
        fi
        [ -n "$job" ] || continue
        if [ -f "out/sweep/${job}_${i}.log" ]; then
            [ -d "out/sweep/${cluster}" ] || do_ mkdir -p "out/sweep/${cluster}"
            do_ mv "out/sweep/${job}_${i}.log" "out/sweep/${cluster}/"
        fi
        for f in "${job}".[oe][0-9]*."${i}" out/sweep/"${job}".[oe][0-9]*."${i}"; do
            [ -f "$f" ] || continue
            if [ ! -s "$f" ]; then
                do_ rm -f "$f"
            else
                [ -d "out/sweep/${cluster}" ] || do_ mkdir -p "out/sweep/${cluster}"
                do_ mv "$f" "out/sweep/${cluster}/"
            fi
        done
    done < <(awk '/^\[\[runs\]\]/ { k++ } /^[[:space:]]*run_label[[:space:]]*=/ { sub(/^[^=]*=[[:space:]]*"/, ""); sub(/".*$/, ""); print }' "$toml")
done
[ "$GO" = 1 ] || echo "(dry run: nothing moved. Add --go to do it.)"
