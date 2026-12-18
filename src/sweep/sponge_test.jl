# ═══════════════════════════════════════════════════════════════════════════
# sponge_test.jl -- a quick check of a 10 km east nudging strip for paper_main
# ═══════════════════════════════════════════════════════════════════════════
#
#   julia --project=. src/sweep/sponge_test.jl          # 500 m (run 1)
#   julia --project=. src/sweep/sponge_test.jl 250      # 250 m (run 2)
#   julia --project=. src/sweep/sponge_test.jl 3        # 250 m, WIDER strip: Lx 60, 20 km
#   julia --project=. src/sweep/sponge_test.jl 4        # 250 m, WEAKER strip: 10 km, 1/1 d
#   julia --project=. src/sweep/sponge_test.jl 5        # 250 m, paper_main's domain: Lx 75, 25 km
#   julia --project=. src/sweep/sponge_test.jl 6        # as 5, 50 days, cos2 taper
#   julia --project=. src/sweep/sponge_test.jl 7        # as 6, v free (u, T, S nudged)
#   julia --project=. src/sweep/sponge_test.jl 8        # as 6, VISCOUS strip (20 m^2/s), T, S nudged 1/1 d
#   julia --project=. src/sweep/sponge_test.jl 9        # as 8, nu4 9e4
#   julia --project=. src/sweep/sponge_test.jl 10       # as 6, weaker y strips: south 24 h, north u 24 h
#   julia --project=. src/sweep/sponge_test.jl 11       # as 10, east strip 1/1 d
#   julia --project=. src/sweep/sponge_test.jl 12       # PM_R, 50 days, NO east strip (open east alone)
#   julia --project=. src/sweep/sponge_test.jl 13-16    # 20 days, no strip, wind +-0.05: Ekman exterior u (13, 14) or u -> 0 (15, 16)
# Runs 3 and 4 test the jitter run 2 left at the strip's inner edge (x = 40
# km, all depths): the rate's kink there, steep for a 10 km strip at 1/0.25 d.
# Each halves (3) or quarters (4) the rate's slope. Neither helped: the edge
# sat 15 km past the break, in the jet's flank. Run 5 is paper_main's new
# domain (Lx 75 km, the strip from x = 50 km, 25 km past the break, 1/0.25 d):
# is its edge clean? At 20 days nearly (a faint vorticity line at x = 50 km),
# but the bunching may return later. Runs 6 and 7 run paper_main's full 50
# days with a smooth taper (east_sponge_shape cos2: the rate's slope is 0 at
# the inner edge, no kink), and 7 also leaves v free (the line is dv/dx where
# the strip cuts the jet flank's v).
# Both still shed noise: 6 an eddy chain along x = 50 km, 7 a bulge in the
# isopycnals there, and both grid-scale ripples spreading inshore (nudging u, v
# at 1/0.25 d, faster than the inertial period, unbalances the strip's flow).
# Runs 8 and 9 nudge no velocity: a Laplacian viscosity rising (cos2) to
# 20 m^2/s at Lx damps the strip's eddies and waves, and T, S are nudged at
# 1/1 d. Run 9 also doubles nu4 (9e4, dx^4/0.5 d) against the ripples.
# Neither helped: run 9 kept water up to 6 C warmer than any initial T in 126
# of ~200 snapshots (check_tmax), a hot spot near the north strip (x 42, y 123
# km) radiating grid-scale rings; run 6 overshot only in its first hours, at
# the south inflow edge. offshore_waves: the offshore ripples are grid-scale w,
# not inertial waves. Runs 10 and 11 are run 6 with weaker y strips: the south
# inflow strip at 24 h (12 h) and the north strip's u at 24 h (6 h), so eddies
# reach the radiation boundary and leave; 11 also nudges the east strip at 1/1 d
# (1/0.25 d).
# Both still rippled offshore (11 more: a weaker strip absorbs less) and both
# kept a feature at the strip's inner edge. Run 12 drops the strip: the open
# east boundary alone (radiation on u, v, T, S; v toward v-inf; eta_geo).
# Runs 13-16 are the wind case, the reason for the strip (PS_Wm02's front):
# no strip, tau = +0.05 (upwelling: 13, 15) and -0.05 (downwelling: 14, 16),
# 20 days. 13, 14 give the east boundary the Ekman profile as its exterior u
# (east_ekman, d = 10 m) with a 1-day pull on inflow; 15, 16 are the controls
# with PM_R's exterior u = 0 at 30 days.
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
arg = isempty(ARGS) ? "500" : ARGS[1]
cases = Dict("500" => 1, "1" => 1, "250" => 2, "2" => 2, "3" => 3, "wide" => 3, "4" => 4, "weak" => 4, "5" => 5, "main" => 5, "6" => 6, "cos2" => 6, "7" => 7, "cos2v" => 7, "8" => 8, "visc" => 8, "9" => 9, "viscnu" => 9, "10" => 10, "yweak" => 10, "11" => 11, "allweak" => 11, "12" => 12, "nostrip" => 12,
             "13" => 13, "14" => 14, "15" => 15, "16" => 16, "17" => 17, "18" => 18, "19" => 19, "20" => 20, "21" => 21, "22" => 22, "23" => 23, "24" => 24, "25" => 25, "26" => 26, "27" => 27)
haskey(cases, arg) || error("sponge_test: 500, 250, 3 (wide), 4 (weak), 5 (main), 6 (cos2), 7 (cos2v), 8 (visc), 9 (viscnu), 10 (yweak), 11 (allweak), 12 (nostrip), 13-16 (wind), 17-19 (zero-gradient east) 20-21 (old shelf) 22-24 (viscous east strip) or 25-27 (offshore waves)")
case = cases[arg]
quick = Dict("sim_days" => 20.0, "Lx" => 50000.0, "east_sponge_width" => 10000.0, "Ly" => 150000.0)
runs = [merge(ref, quick, Dict("run_label" => "ST_s10_dx500_Ly150", "dx" => 500.0, "nu4" => 9.0e5)),
        merge(ref, quick, Dict("run_label" => "ST_s10_dx250_Ly150", "dx" => 250.0)),
        merge(ref, quick, Dict("run_label" => "ST_s20_dx250_Ly150", "dx" => 250.0,
                               "Lx" => 60000.0, "east_sponge_width" => 20000.0)),
        merge(ref, quick, Dict("run_label" => "ST_s10d1_dx250_Ly150", "dx" => 250.0,
                               "east_sponge_days" => 1.0)),
        merge(ref, quick, Dict("run_label" => "ST_s25_dx250_Lx75", "dx" => 250.0,
                               "Lx" => 75000.0, "east_sponge_width" => 25000.0)),
        merge(ref, quick, Dict("run_label" => "ST_s25c_dx250_Lx75_50d", "dx" => 250.0, "sim_days" => 50.0,
                               "Lx" => 75000.0, "east_sponge_width" => 25000.0, "east_sponge_shape" => "cos2")),
        merge(ref, quick, Dict("run_label" => "ST_s25cv_dx250_Lx75_50d", "dx" => 250.0, "sim_days" => 50.0,
                               "Lx" => 75000.0, "east_sponge_width" => 25000.0, "east_sponge_shape" => "cos2",
                               "east_sponge_v" => false)),
        merge(ref, quick, Dict("run_label" => "ST_s25visc_dx250_Lx75_50d", "dx" => 250.0, "sim_days" => 50.0,
                               "Lx" => 75000.0, "east_sponge_width" => 25000.0, "east_sponge_shape" => "cos2",
                               "east_sponge_u" => false, "east_sponge_v" => false, "east_sponge_days" => 1.0,
                               "east_sponge_visc" => 20.0)),
        merge(ref, quick, Dict("run_label" => "ST_s25visc_nu9e4_dx250_Lx75_50d", "dx" => 250.0, "sim_days" => 50.0,
                               "Lx" => 75000.0, "east_sponge_width" => 25000.0, "east_sponge_shape" => "cos2",
                               "east_sponge_u" => false, "east_sponge_v" => false, "east_sponge_days" => 1.0,
                               "east_sponge_visc" => 20.0, "nu4" => 9.0e4)),
        merge(ref, quick, Dict("run_label" => "ST_s25c_yweak_dx250_Lx75_50d", "dx" => 250.0, "sim_days" => 50.0,
                               "Lx" => 75000.0, "east_sponge_width" => 25000.0, "east_sponge_shape" => "cos2",
                               "inflow_tau_hours" => 24.0, "outflow_sponge_hours" => 24.0)),
        merge(ref, quick, Dict("run_label" => "ST_s25c1d_yweak_dx250_Lx75_50d", "dx" => 250.0, "sim_days" => 50.0,
                               "Lx" => 75000.0, "east_sponge_width" => 25000.0, "east_sponge_shape" => "cos2",
                               "inflow_tau_hours" => 24.0, "outflow_sponge_hours" => 24.0, "east_sponge_days" => 1.0)),
        merge(ref, quick, Dict("run_label" => "ST_nostrip_dx250_Lx75_50d", "dx" => 250.0, "sim_days" => 50.0,
                               "Lx" => 75000.0, "east_sponge_width" => 0.0)),
        merge(ref, quick, Dict("run_label" => "ST_Wp05_ek_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "east_sponge_width" => 0.0,
                               "wind_stress" => 0.05, "east_ekman" => true, "east_u_inflow_days" => 1.0)),
        merge(ref, quick, Dict("run_label" => "ST_Wm05_ek_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "east_sponge_width" => 0.0,
                               "wind_stress" => -0.05, "east_ekman" => true, "east_u_inflow_days" => 1.0)),
        merge(ref, quick, Dict("run_label" => "ST_Wp05_u0_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "east_sponge_width" => 0.0,
                               "wind_stress" => 0.05)),
        merge(ref, quick, Dict("run_label" => "ST_Wm05_u0_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "east_sponge_width" => 0.0,
                               "wind_stress" => -0.05)),
        # 17-19: zero-gradient u, T, S at x = Lx, v free (east_bc_test cases 9-11)
        merge(ref, quick, Dict("run_label" => "ST_grts_nowind_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "sim_days" => 30.0, "east_sponge_width" => 0.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false)),
        merge(ref, quick, Dict("run_label" => "ST_grts_Wm05_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "wind_stress" => -0.05, "east_sponge_width" => 0.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false)),
        merge(ref, quick, Dict("run_label" => "ST_grts_Wp05_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "wind_stress" => 0.05, "east_sponge_width" => 0.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false)),
        # 20-21: SR_Zs5_Ls40k_v010's domain and shelf (params_shoal_ref.toml: 120 x 160 km,
        # coastal ramp, slope to -25 m by 12 km, break at 63.5 km, 5 km wide, to -50 m,
        # shoal at y = 60 km) with PM_R's shoal, drag and numerics; no wind, 30 d.
        # 20: SR's east boundary (40 km strip at 1/0.25 d, radiation); 21: as 17.
        merge(ref, quick, Dict("run_label" => "ST_oldshelf_strip40_dx250", "dx" => 250.0, "Lx" => 120000.0, "Ly" => 160000.0, "shoal_y0" => 60000.0, "Zsh" => -25.0, "shelf_profile" => "param", "shelf_break_end" => 12000.0, "break_distance" => 63500.0, "rise_width" => 5000.0, "h_deep" => -50.0, "sim_days" => 30.0, "east_sponge_width" => 40000.0)),
        merge(ref, quick, Dict("run_label" => "ST_oldshelf_grts_dx250", "dx" => 250.0, "Lx" => 120000.0, "Ly" => 160000.0, "shoal_y0" => 60000.0, "Zsh" => -25.0, "shelf_profile" => "param", "shelf_break_end" => 12000.0, "break_distance" => 63500.0, "rise_width" => 5000.0, "h_deep" => -50.0, "sim_days" => 30.0, "east_sponge_width" => 0.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false)),
        # 22-24: zero-gradient east (as 17-19) plus a VISCOUS-ONLY strip: the last
        # 10 km, cos2 ramp to 20 m^2/s horizontal Laplacian viscosity, no nudging.
        # Run 12 (radiation, no strip) blew up at x = Lx after day 40; 17 tracked it to day 30.
        #   22 no wind, strip, 50 d    23 no wind, NO strip, 50 d (17 run on)    24 tau -0.05, strip, 20 d
        merge(ref, quick, Dict("run_label" => "ST_grts_visc_nowind_dx250_Lx75_50d", "dx" => 250.0, "Lx" => 75000.0, "sim_days" => 50.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false, "east_sponge_width" => 10000.0, "east_sponge_shape" => "cos2", "east_sponge_visc" => 20.0, "east_sponge_nudge" => false)),
        merge(ref, quick, Dict("run_label" => "ST_grts_nowind_dx250_Lx75_50d", "dx" => 250.0, "Lx" => 75000.0, "sim_days" => 50.0, "east_sponge_width" => 0.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false)),
        merge(ref, quick, Dict("run_label" => "ST_grts_visc_Wm05_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "wind_stress" => -0.05, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false, "east_sponge_width" => 10000.0, "east_sponge_shape" => "cos2", "east_sponge_visc" => 20.0, "east_sponge_nudge" => false)),
        # 25-27: run 22 (zero-gradient east + viscous strip, no wind), 30 d, against the
        # few-km offshore ripples (resolved waves, not 2dx: offshore_waves, 2026-12-18).
        # 25: south inflow strip at 48 h, slower than the 20.7 h inertial period (12 h nudges
        # u, v, T, S but not eta); 26: nu4 9e4 (PS_R's); 27: both.
        merge(ref, quick, Dict("run_label" => "ST_visc_in48_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "sim_days" => 30.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false, "east_sponge_width" => 10000.0, "east_sponge_shape" => "cos2", "east_sponge_visc" => 20.0, "east_sponge_nudge" => false, "inflow_tau_hours" => 48.0)),
        merge(ref, quick, Dict("run_label" => "ST_visc_nu9e4_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "sim_days" => 30.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false, "east_sponge_width" => 10000.0, "east_sponge_shape" => "cos2", "east_sponge_visc" => 20.0, "east_sponge_nudge" => false, "nu4" => 9.0e4)),
        merge(ref, quick, Dict("run_label" => "ST_visc_in48_nu9e4_dx250_Lx75", "dx" => 250.0, "Lx" => 75000.0, "sim_days" => 30.0, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false, "east_sponge_width" => 10000.0, "east_sponge_shape" => "cos2", "east_sponge_visc" => 20.0, "east_sponge_nudge" => false, "inflow_tau_hours" => 48.0, "nu4" => 9.0e4))]

table = joinpath(here, "params_sponge_test.toml")
tmp = table * ".tmp$(getpid())"                # write, then rename: the array's jobs start together
open(tmp, "w") do io
    println(io, "# Written by src/sweep/sponge_test.jl from params_paper_main.toml's PM_R: do not edit.")
    println(io, "# 20 days, Lx 50 km, east strip 10 km, Ly 150 km; run 1 dx 500 m nu4 9e5, run 2 dx 250 m, run 3 250 m Lx 60 strip 20 km, run 4 250 m strip 1/1 d, run 5 250 m Lx 75 strip 25 km; runs 6-7 as 5, 50 d, cos2 taper (7: v free); 8-9 viscous strip 20 m^2/s, T S 1/1 d (9: nu4 9e4); 10-11 as 6, south strip 24 h, north u 24 h (11: east 1/1 d); 12 no east strip, 50 d; 13-16 no strip, 20 d, wind +-0.05, Ekman exterior u (13-14) or u -> 0 (15-16); 17-19 no strip, zero-gradient u, T, S at x = Lx, v free: no wind 30 d, wind -0.05, +0.05 20 d; 20-21 SR_Zs5_Ls40k_v010's domain and shelf (120 x 160 km, break 63.5 km) with PM_R's shoal, no wind, 30 d: 20 SR's 40 km east strip, 21 zero-gradient east; 22-24 zero-gradient east with a viscous-only 10 km cos2 strip to 20 m^2/s (22 no wind 50 d, 24 tau -0.05 20 d), 23 the same with no strip, no wind, 50 d; 25-27 run 22 for 30 d with the inflow strip at 48 h (25), nu4 9e4 (26), both (27).\n")
    TOML.print(io, Dict("runs" => runs); sorted = true)
end
mv(tmp, table; force = true)
@info "sponge_test: $(runs[case]["run_label"]), table $table"

ENV["SWEEP_PARAMS"] = "params_sponge_test.toml"
ENV["SWEEP_CLUSTER"] = "sponge_test"
empty!(ARGS); push!(ARGS, string(case))
include(joinpath(here, "sweep_driver.jl"))
