# ═══════════════════════════════════════════════════════════════════════════
# sponge_test.jl -- a quick check of a 10 km east nudging strip for paper_main
# ═══════════════════════════════════════════════════════════════════════════
#
#   julia --project=. src/sweep/sponge_test.jl 1     # PM_R, no wind
#   julia --project=. src/sweep/sponge_test.jl 2     # PM_R, downwelling wind (tau = -0.02 N/m^2)
#
# PM_R of params_paper_main.toml with:
#   dx 500 m, 20 days            (quick: ~1/8 the cells of the 250 m run)
#   Lx 50 km, east strip 10 km   (nudging over x = 40-50 km)
# everything else as PM_R (bottom, water, drag, nu4, open boundaries, dye).
# Case 2 is the test that matters: paper_sweep's narrow east strip made a
# spurious front at the east boundary under downwelling wind (PS_Wm02).
#
# Writes src/sweep/params_sponge_test.toml (both cases, built from PM_R each
# time, so it follows params_paper_main.toml) and runs one case through
# sweep_driver.jl. Output sweep_output/sponge_test/; nothing else changes.
# Run from the repo root, on a GPU if there is one (a few minutes; hours on a
# laptop CPU). Then, in MATLAB from tools/ (paper and cmocean on the path):
#   pf_energy_maps('cluster', 'sponge_test', 'Xmax', 50, 'span', [10 20])
# and look at x = 35-50 km: no EKE, MAPE or C_BC band piling up inshore of
# the strip edge (x = 40 km), and the jet's offshore edge undisturbed.
# ═══════════════════════════════════════════════════════════════════════════
using TOML

isempty(ARGS) && error("usage: julia --project=. src/sweep/sponge_test.jl <1 (no wind) | 2 (downwelling)>")
case = parse(Int, ARGS[1])
case in (1, 2) || error("sponge_test: case 1 (no wind) or 2 (downwelling)")

here = @__DIR__
ref = first(r for r in TOML.parsefile(joinpath(here, "params_paper_main.toml"))["runs"] if r["run_label"] == "PM_R")
quick = Dict("dx" => 500.0, "sim_days" => 20.0, "Lx" => 50000.0, "east_sponge_width" => 10000.0)
runs = [merge(ref, quick, Dict("run_label" => "ST_s10_dx500", "wind_stress" => 0.0)),
        merge(ref, quick, Dict("run_label" => "ST_s10_dx500_Wm02", "wind_stress" => -0.02))]

table = joinpath(here, "params_sponge_test.toml")
open(table, "w") do io
    println(io, "# Written by src/sweep/sponge_test.jl from params_paper_main.toml's PM_R: do not edit.")
    println(io, "# dx 500 m, 20 days, Lx 50 km, east strip 10 km; run 2 with downwelling wind.\n")
    TOML.print(io, Dict("runs" => runs); sorted = true)
end
@info "sponge_test: case $case ($(runs[case]["run_label"])), table $table"

ENV["SWEEP_PARAMS"] = "params_sponge_test.toml"
ENV["SWEEP_CLUSTER"] = "sponge_test"
empty!(ARGS); push!(ARGS, string(case))
include(joinpath(here, "sweep_driver.jl"))
