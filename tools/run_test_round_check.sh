#!/bin/bash
# run_test_round_check.sh -- quick health check of the paper sweep's test round
# (runs 1-2: PS_R, PS_Wp02), on Derecho/Casper. Queued automatically by
# src/sweep/submit_paper_sweep_test.sh (check_paper_sweep_test.pbs.template,
# afterany the test array); by hand:
#
#   bash tools/run_test_round_check.sh
#
# 1. The run logs (out/sweep/paper_sweep/ps_1.log, ps_2.log): the last health
#    line (day reached, max speeds, CFL) and any NaN / error lines.
# 2. tools/test_round_check.m: completion, finite fields, speeds, KE settled
#    over days 20-50, the volume budget per window, the east edge (pile-up,
#    Ekman layer against tau/(rho0 f)), the inflow against PS_R's.
#    Writes plots/test_round_check_paper_sweep_test.png.
# 3. tools/steering_test.m on PS_R and PS_Wp02 against the earlier Zs 0 shoal
#    runs (CP_Zs0_L15, the same shoal length; PT2E_Zs0_L10, the same setup),
#    eps held at the bathy fit. Writes plots/steering_test_paper_sweep_test.{png,csv}.
# Ends with ALL PASS or SOMETHING TO LOOK AT.
ROOT="/glade/work/nguyen/unc-shoals"
LOGDIR="${ROOT}/out/sweep/paper_sweep"
EPS_BATHY=0.645     # the bathy fit (12 shoal runs, last 30 days, 2026-12-10)

echo "=== run logs ==="
for n in 1 2; do
    log="${LOGDIR}/ps_${n}.log"
    if [ ! -f "$log" ]; then echo "ps_${n}: NO LOG (${log})"; continue; fi
    echo "--- ps_${n}.log"
    grep -m1 -i "run_label\|label" "$log" || true
    grep "health:" "$log" | tail -n 1 || echo "  no health line"
    nbad=$(grep -ciE "nan|error|exception|killed" "$log" || true)
    echo "  lines with NaN/error/exception/killed: ${nbad}"
    [ "${nbad:-0}" -gt 0 ] && grep -iE "nan|error|exception|killed" "$log" | head -n 5
done

source "$(dirname "${BASH_SOURCE[0]}")/load_matlab.sh" analysis || exit $?
cd "${ROOT}/tools"
echo "=== test_round_check ==="
matlab -nodisplay -nosplash -batch "\
    test_round_check('paper_sweep');"
echo "=== steering_test paper_sweep_test (eps held at ${EPS_BATHY}) ==="
matlab -nodisplay -nosplash -batch "\
    addpath(genpath('cmocean')); \
    steering_test({'paper_sweep/PS_R', 'paper_sweep/PS_Wp02', 'capeprofile/CP_Zs0_L15', 'capeprofile/CP_cape', \
                   'preprod_test2_east/PT2E_Zs0_L10', 'preprod_test2_east/PT2E_cape'}, \
                  'name', 'paper_sweep_test', 'eps', ${EPS_BATHY});"
echo "=== done: plots/test_round_check_paper_sweep_test.png, plots/steering_test_paper_sweep_test.{png,csv} ==="
