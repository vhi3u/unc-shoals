# ═══════════════════════════════════════════════════════════════════════════
# sponge_test.jl -- a quick check of a 10 km east nudging strip for paper_main
# ═══════════════════════════════════════════════════════════════════════════
#
#   julia --project=. src/sweep/sponge_test.jl          # 500 m (run 1)
#   julia --project=. src/sweep/sponge_test.jl 250      # 250 m (run 2)
#
# PM_R of params_paper_main.toml (the reference: L_s 20 km, Z_s 0, no wind) with:
#   dx 500 m or 250 m, 20 days
#   Lx 50 km, east strip 10 km   (nudging over x = 40-50 km)
#   Ly 150 km                    (the wake reached the outflow strip at Ly 100)
#   nu4 9e5 at 500 m             (dx^4/1 day at 500 m is 7.2e5; 4.5e4, the 250 m
#                                 value, left grid-scale noise offshore); PM_R's
#                                 4.5e4 at 250 m. The 500 m run overshot T by
#                                 4.6 C in the NE strip corner (check_tmax); the
#                                 250 m run tells whether that is the grid.
# everything else as PM_R (bottom, water, drag, nu4, open boundaries, dye).
# No wind: paper_sweep's narrow east strip made its spurious front under
# downwelling wind (PS_Wm02), so a pass here does not clear the wind runs.
#
# Writes src/sweep/params_sponge_test.toml (built from PM_R each time, so it
# follows params_paper_main.toml) and runs it through
# sweep_driver.jl. Output sweep_output/sponge_test/; nothing else changes.
# Run from the repo root, on a GPU if there is one (a few minutes; hours on a
# laptop CPU). Then, from the repo root:
#   PF_SPAN="10 20" bash tools/paper/run_pf_energy_maps.sh sponge_test   (shell)
# and look at x = 35-50 km: no EKE, MAPE or C_BC band piling up inshore of
# the strip edge (x = 40 km), and the jet's offshore edge undisturbed.
# ═══════════════════════════════════════════════════════════════════════════
using TOML

here = @__DIR__
ref = first(r for r in TOML.parsefile(joinpath(here, "params_paper_main.toml"))["runs"] if r["run_label"] == "PM_R")
dx = isempty(ARGS) ? 500 : parse(Int, ARGS[1])
dx in (500, 250) || error("sponge_test: dx 500 or 250")
quick = Dict("sim_days" => 20.0, "Lx" => 50000.0, "east_sponge_width" => 10000.0, "Ly" => 150000.0)
runs = [merge(ref, quick, Dict("run_label" => "ST_s10_dx500_Ly150", "dx" => 500.0, "nu4" => 9.0e5)),
        merge(ref, quick, Dict("run_label" => "ST_s10_dx250_Ly150", "dx" => 250.0))]
case = dx == 500 ? 1 : 2

table = joinpath(here, "params_sponge_test.toml")
open(table, "w") do io
    println(io, "# Written by src/sweep/sponge_test.jl from params_paper_main.toml's PM_R: do not edit.")
    println(io, "# 20 days, Lx 50 km, east strip 10 km, Ly 150 km; run 1 dx 500 m nu4 9e5, run 2 dx 250 m.\n")
    TOML.print(io, Dict("runs" => runs); sorted = true)
end
@info "sponge_test: $(runs[case]["run_label"]), table $table"

ENV["SWEEP_PARAMS"] = "params_sponge_test.toml"
ENV["SWEEP_CLUSTER"] = "sponge_test"
empty!(ARGS); push!(ARGS, string(case))
include(joinpath(here, "sweep_driver.jl"))
