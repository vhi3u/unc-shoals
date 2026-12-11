#!/bin/bash
# submit_paper_sweep_rest.sh -- the rest of the paper sweep (params_paper_sweep.toml runs 3-28).
#
#   bash src/sweep/submit_paper_sweep_rest.sh
#
# Run this after the test round (submit_paper_sweep_test.sh) has finished and
# its two runs look right. Runs 3-28 on the develop queue
# (submit_paper_sweep_derecho.pbs.template, 3 h each, ~1 h per 50 days), up to
# 8 running at once, then the animations of the whole sweep
# (vis_paper_sweep.pbs.template, afterany on every run; it redraws runs 1-2 too).
# Run from the repo root on a Derecho login node.
#
# develop caps the size of one array ("Array job exceeds server or queue size
# limit"), so the runs go in as several arrays: the largest size the queue takes,
# found by trying 26, 16, 13, ... on the first one. Only the subjob range changes
# (-J on the command line overrides the template's #PBS -J); nothing is passed
# with -v. No array is ever a single run (PBS arrays need at least two).
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
tmpl="$d/submit_paper_sweep_derecho.pbs.template"
first=3; last=28

# chunks of size c over first..last, no chunk of one run
chunks_() {
    local c=$1 a=$first out=()
    while [ "$a" -le "$last" ]; do
        local b=$(( a + c - 1 )); [ "$b" -gt "$last" ] && b=$last
        out+=("$a-$b"); a=$(( b + 1 ))
    done
    local n=${#out[@]} lastc=${out[$(( ${#out[@]} - 1 ))]}
    if [ "$n" -gt 1 ] && [ "${lastc%-*}" = "${lastc#*-}" ]; then   # tail of one run
        local prev=${out[$(( n - 2 ))]}
        local pa=${prev%-*} pb=${prev#*-}
        out[$(( n - 2 ))]="$pa-$(( pb - 1 ))"; out[$(( n - 1 ))]="$(( pb ))-$last"
    fi
    echo "${out[@]}"
}

ids=()
for c in 26 16 13 10 8 6 5 4 3 2; do
    set -- $(chunks_ "$c")
    if rid=$(qsub -J "$1" "$tmpl" 2>/dev/null); then
        echo "queued ${rid}  runs $1   (arrays of up to $c runs)"
        ids+=("$rid"); shift
        for r in "$@"; do
            rid=$(qsub -J "$r" "$tmpl")
            echo "queued ${rid}  runs $r"
            ids+=("$rid")
        done
        break
    fi
done
if [ ${#ids[@]} -eq 0 ]; then
    echo "qsub refused every array size; check: qstat -Qf develop | grep -i array" >&2
    exit 1
fi
dep=$(IFS=:; echo "${ids[*]}")
vid=$(qsub -W depend=afterany:${dep} "$d/vis_paper_sweep.pbs.template")
echo "queued ${vid}  (vis_paper_sweep.pbs.template), held until all runs finish"
echo "Check: qstat -u \$USER   (held jobs show H)"
