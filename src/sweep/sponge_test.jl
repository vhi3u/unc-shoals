# ═══════════════════════════════════════════════════════════════════════════
# sponge_test.jl -- a quick check of a 10 km east nudging strip for paper_main
# ═══════════════════════════════════════════════════════════════════════════
#
#   julia --project=. src/sweep/sponge_test.jl
#
# PM_R of params_paper_main.toml (the reference: L_s 20 km, Z_s 0, no wind) with:
#   dx 500 m, 20 days            (quick: ~1/8 the cells of the 250 m run)
#   Lx 50 km, east strip 10 km   (nudging over x = 40-50 km)
# everything else as PM_R (bottom, water, drag, nu4, open boundaries, dye).
# No wind: paper_sweep's narrow east strip made its spurious front under
# downwelling wind (PS_Wm02), so a pass here does not clear the wind runs.
#
# Writes src/sweep/params_sponge_test.toml (built from PM_R each time, so it
# follows params_paper_main.toml) and runs it through
# sweep_driver.jl. Output sweep_output/sponge_test/; nothing else changes.
# Run from the repo root, on a GPU if there is one (a few minutes; hours on a
# laptop CPU). Then, in MATLAB from tools/ (paper and cmocean on the path):
#   pf_energy_maps('cluster', 'sponge_test', 'Xmax', 50, 'span', [10 20])
# and look at x = 35-50 km: no EKE, MAPE or C_BC band piling up inshore of
# the strip edge (x = 40 km), and the jet's offshore edge undisturbed.
# ═══════════════════════════════════════════════════════════════════════════
using TOML

here = @__DIR__
ref = first(r for r in TOML.parsefile(joinpath(here, "params_paper_main.toml"))["runs"] if r["run_label"] == "PM_R")
quick = Dict("dx" => 500.0, "sim_days" => 20.0, "Lx" => 50000.0, "east_sponge_width" => 10000.0)
runs = [merge(ref, quick, Dict("run_label" => "ST_s10_dx500"))]

table = joinpath(here, "params_sponge_test.toml")
open(table, "w") do io
    println(io, "# Written by src/sweep/sponge_test.jl from params_paper_main.toml's PM_R: do not edit.")
    println(io, "# dx 500 m, 20 days, Lx 50 km, east strip 10 km.\n")
    TOML.print(io, Dict("runs" => runs); sorted = true)
end
@info "sponge_test: $(runs[1]["run_label"]), table $table"

ENV["SWEEP_PARAMS"] = "params_sponge_test.toml"
ENV["SWEEP_CLUSTER"] = "sponge_test"
empty!(ARGS); push!(ARGS, "1")
include(joinpath(here, "sweep_driver.jl"))
