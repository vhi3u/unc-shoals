# test_bottom_cells.jl -- bottom representation and drag, on a gentle shoal
#
# WHY. Three questions about the sweep's bottom, each decided before the drag
# sweep is run on the Diamond geometry:
#
# 1  STAIRCASE. Our shoal's flanks slope at ~0.002. GridFittedBottom turns
#    that into a staircase: a Δz riser every Δz / 0.002 m (1 m every 500 m at
#    Δz = 1 m). Each riser is a small obstacle, which can add form drag,
#    grid-scale w and mixing that a smooth bottom would not: spurious friction,
#    in runs we would use to argue that friction dominates. PartialCellBottom
#    trims the bottom cell of each column to the true depth.
# 2  DRAG LAW. The sweep sets C_d from the log law at z1 = Δz/2,
#    C_d = (κ / ln(z1/z0))^2, so refining Δz raises C_d (2.8e-3 at 1 m, 4.2e-3
#    at 0.25 m). The stress is unchanged only if the model's near-bed u falls
#    with the log law too. "log" cases test that; "fix" cases hold C_d at its
#    Δz = 1 m value instead. Here the log law uses each column's own bottom
#    cell height (a partial cell is thinner, so its C_d is larger).
# 3  SELF-SIMILARITY. Scaling every length (domain, depths, shoal, grid, z0)
#    by s and the current by s keeps Ro, Fr and C_d L/h, on the same number
#    of cells. An exactly dimensionless model would give identical
#    dimensionless results; differences come from the model's own dimensional
#    constants (CATKE's).
#
# SETUP. A periodic f-plane channel, 20 km across (x) by 40 km along (y), 25 m
# deep (all times s). Shelf 24 m; one shoal with a 5 m crest, its axis along x
# (as in the sweep: the alongshore current crosses it), Gaussian across with
# sigma = 4.6 km (the Diamond default), 12 km long. N^2 = 2.1e-4, buoyancy
# tracer. A body force holds a northward current: Fu = -f V0 (the geostrophic
# pressure gradient of v = V0) and Fv = C_d V0^2 / H (the flat shelf's drag at
# the nominal C_d), so the flat shelf settles near V0. Whatever the shoal adds
# -- form drag, real or spurious -- comes out of the domain momentum budget,
# H (Fv - f U - dV/dt) = skin + form (the current also turns, so V alone is
# not the measure).
# Model as in the sweep: hydrostatic, CATKE, WENO(5), split-explicit free
# surface, quadratic drag on bottom facets only.
#
# CASES (CASES env var, comma separated; local runs only), named <kind>_<dz>[_fix][_s<scale>]:
#   kind   gfb (shoal, GridFittedBottom), pcb (shoal, PartialCellBottom),
#          flat (no shoal: the skin drag alone, at that Δz and drag law)
#   dz     vertical spacing (m) at s = 1
#   _fix   C_d fixed at the log law's Δz = 1 m value (else log law per column)
#   _s<s>  scale every length and the current by s (same cell counts)
#   _dt<t> cap the time step at t seconds (else 10 min x Δx / 500 m)
#   _mf<f> PartialCellBottom minimum fractional cell height f (else MIN_FRAC)
#   _cfl<c> the time step wizard's CFL (else 0.5)
#   _nolim no drag limit on Δt (else on: see run_case)
#   _ff    forcing fixed at the Δz = 1 m C_d whatever the drag law, so runs at
#          different Δz are pushed equally (log-law runs without it are pushed
#          in proportion to their nominal C_d, which confounds a Δz comparison)
# Default: the 9 staircase cases (gfb, pcb, flat at Δz = 1, 0.5, 0.25), the 6
# drag-law cases (pcb and flat _fix at the same Δz), 2 scaling cases
# (pcb_1.0 at s = 0.5 and 2) and 4 stability cases.
#
# STABILITY CASES (2026-12-01). pcb_0.5, pcb_0.25 and pcb_0.5_fix blew up;
# every flat and Δx/Δz = 250 case ran. Suspect: the bottom drag is explicit
# and divides by the bottom cell's own height, so its damping rate is
# C_d |u| / h_cell, largest on the thinnest partial cells (MIN_FRAC x Δz:
# 0.1 m at Δz = 0.5, 0.05 m at 0.25, where the per-cell log law also gives
# the largest C_d, 5.7e-3 and 7.5e-3). The wizard limits only advection, so
# Δt grows until rate x Δt nears 1. Tests:
#   pcb_0.5_dt60, pcb_0.25_dt30  Δt capped below h_cell / (C_d |u|): run if drag
#   pcb_0.5_mf0.5                thinnest cell 0.25 m instead of 0.1 m: runs if drag
#   pcb_0.5_cfl0.1               the AB2 + wizard advice (Oceananigans discussion
#                                #4162); also shrinks Δt, so not decisive alone
# RESULT: all four ran 15 days, V/V0 1.037 in each 0.5 m one; _mf0.5 ran at
# 174-270 s, the Δt pcb_0.5_fix blew up at. So it is the drag on the thin
# cells, and every case now has the drag limit on Δt (run_case). Cases that
# finished before it (all but the pcb_0.5/0.25 failures) ran without it. With
# u_max the domain maximum the limit is conservative (pcb_1.0 ran stably at
# 300 s, where it would allow ~90 s); since V/V0 did not change between the
# Δt fixes above, the earlier cases need no rerun.
#
# VERTICAL RESOLUTION CASES (2026-12-02). With the log law per cell and
# PartialCellBottom (minimum fraction 0.5), as the roughness sweep uses, and
# the forcing fixed (_ff), at Δz = 1, 0.5, 0.25, 0.125 m with flat twins: does
# the shoal's form drag and wake converge? The earlier log-law runs rose 23%
# (form) and ~75% (lee EKE) from 1 to 0.25 m but were pushed harder at finer Δz.
#
# Per run, under OUT/<case>/:
#   ts.nc       hourly domain means V, U, KE and the run's parameters
#   fields.nc   3D u, v, w, b every 6 h over the last 3 days
#   top.nc      surface u, v every 3 h
#   bottom.nc   the intended bottom z_b, and per column the bottom fluid
#               cell's index, height and C_d (what the model actually used)
# Read: tools/run_bottom_cells_compare.sh (MATLAB).
#
# Env: CASES, DAYS (15), DX (250), V0 (0.075), OUT (output root), ARCH (cpu
# to force the CPU), MIN_FRAC (PartialCellBottom minimum fractional cell
# height, 0.2).
#
#   julia --project=. src/test_bottom_cells.jl
#   CASES=gfb_1.0,pcb_1.0 DAYS=2 DX=1000 ARCH=cpu julia --project=. src/test_bottom_cells.jl   # smoke test

using Oceananigans
using Oceananigans.Units
using Oceananigans.ImmersedBoundaries: PartialCellBottom, GridFittedBottom, immersed_cell
using Oceananigans.Operators: Δzᶠᶜᶜ, Δzᶜᶠᶜ, Δzᶜᶜᶜ
using Oceananigans.Models.BulkDragBoundaryConditions: speed²ᶠᶜᶜ, speed²ᶜᶠᶜ
using Printf: @sprintf
using NCDatasets
using CUDA: has_cuda_gpu

arch = (get(ENV, "ARCH", "auto") == "cpu" || !has_cuda_gpu()) ? CPU() : GPU()
@info "Architecture: $(arch)"

const f₀   = 2 * 7.292115e-5 * sind(35.2480)
const N²   = 2.1e-4
const κ_vk = 0.4
V₀_ref   = parse(Float64, get(ENV, "V0", "0.075"))
days_run = parse(Float64, get(ENV, "DAYS", "15"))
Δh_ref   = parse(Float64, get(ENV, "DX", "250"))
min_frac = parse(Float64, get(ENV, "MIN_FRAC", "0.2"))
out_root = get(ENV, "OUT", joinpath(@__DIR__, "..", "sweep_output", "bottom_cells"))
default_cases = "gfb_1.0,pcb_1.0,flat_1.0,gfb_0.5,pcb_0.5,flat_0.5,gfb_0.25,pcb_0.25,flat_0.25," *
                "pcb_1.0_fix,flat_1.0_fix,pcb_0.5_fix,flat_0.5_fix,pcb_0.25_fix,flat_0.25_fix," *
                "pcb_1.0_s0.5,pcb_1.0_s2," *
                "pcb_0.5_dt60,pcb_0.25_dt30,pcb_0.5_mf0.5,pcb_0.5_cfl0.1," *
                "pcb_1.0_mf0.5_ff,pcb_0.5_mf0.5_ff,pcb_0.25_mf0.5_ff,pcb_0.125_mf0.5_ff," *
                "flat_1.0_ff,flat_0.5_ff,flat_0.25_ff,flat_0.125_ff"
cases = split(get(ENV, "CASES", default_cases), ",")

# geometry at s = 1 (m)
const G = (Lx=20e3, Ly=40e3, Lz=25.0, H=24.0, crest=5.0, σ=4.6e3, x_s=10e3, L_s=6e3, y_s=12e3, z0=2.5e-4)

const DRAG_DT_FRAC = 0.3   # Δt <= DRAG_DT_FRAC x h_min / (C_d,max u_max); see run_case

@inline cd_log(Δz, z0) = (κ_vk / log(Δz / 2 / z0))^2

# quadratic drag on bottom facets, C_d either fixed or from the log law at
# half the height of this cell (a partial cell's own height on a PCB grid)
@inline function drag_u(i, j, k, grid, clock, fields, p)
    Cd = ifelse(p.fixed, p.Cd, cd_log(Δzᶠᶜᶜ(i, j, k, grid), p.z0))
    return @inbounds -Cd * sqrt(speed²ᶠᶜᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.u[i, j, k]
end
@inline function drag_v(i, j, k, grid, clock, fields, p)
    Cd = ifelse(p.fixed, p.Cd, cd_log(Δzᶜᶠᶜ(i, j, k, grid), p.z0))
    return @inbounds -Cd * sqrt(speed²ᶜᶠᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.v[i, j, k]
end

@inline u_force(x, y, z, t, p) = p.Fu
@inline v_force(x, y, z, t, p) = p.Fv

function parse_case(name)
    tok = split(name, "_")
    kind = String(tok[1]); Δz = parse(Float64, tok[2])
    fixed = "fix" in tok
    st = filter(t -> startswith(t, "s") && length(t) > 1, tok[3:end])
    s = isempty(st) ? 1.0 : parse(Float64, st[1][2:end])
    opt(prefix) = (t = filter(t -> startswith(t, prefix) && length(t) > length(prefix), tok[3:end]);
                   isempty(t) ? nothing : parse(Float64, t[1][length(prefix)+1:end]))
    dt_cap = opt("dt"); mf = opt("mf"); cfl = opt("cfl")
    kind in ("gfb", "pcb", "flat") || error("unknown kind $(kind) in $(name)")
    limit = !("nolim" in tok)
    ff = "ff" in tok
    return (; kind, Δz, fixed, s, limit, ff,
              dt_cap, min_frac=something(mf, min_frac), cfl=something(cfl, 0.5))
end

function build_grid(arch, c)
    s = c.s
    Lx, Ly, Lz = G.Lx * s, G.Ly * s, G.Lz * s
    Δh, Δz = Δh_ref * s, c.Δz * s
    Nx, Ny, Nz = round(Int, Lx / Δh), round(Int, Ly / Δh), round(Int, Lz / Δz)
    grid = RectilinearGrid(arch; size=(Nx, Ny, Nz), halo=(4, 4, 4),
                           x=(0, Lx), y=(0, Ly), z=(-Lz, 0), topology=(Periodic, Periodic, Bounded))
    H, crest, σ, x_s, L_s, y_s = G.H * s, G.crest * s, G.σ * s, G.x_s * s, G.L_s * s, G.y_s * s
    zb = c.kind == "flat" ? ((x, y) -> -H) :
         ((x, y) -> -H + (H - crest) * exp(-((y - y_s) / σ)^2) * exp(-((x - x_s) / L_s)^4))
    ib = c.kind == "pcb" ? PartialCellBottom(zb; minimum_fractional_cell_height=c.min_frac) : GridFittedBottom(zb)
    return ImmersedBoundaryGrid(grid, ib), zb, (; Lx, Ly, Lz, Δh, Δz, Nx, Ny, Nz, H, crest, σ, x_s, L_s, y_s)
end

function run_case(name)
    c = parse_case(name)
    ibg, zb, g = build_grid(arch, c)
    V₀ = V₀_ref * c.s
    z0 = G.z0 * c.s
    Cd_nom = cd_log(g.Δz, z0)                   # the flat shelf's C_d with full cells
    Cd_fix = cd_log(1.0 * c.s, z0)              # the Δz = 1 m value (at this scale)
    Cd_F = (c.fixed || c.ff) ? Cd_fix : Cd_nom  # what the forcing assumes (_ff: the Δz = 1 m value at every Δz)
    p = (; fixed=c.fixed, Cd=Cd_fix, z0)
    ubc = FieldBoundaryConditions(immersed=ImmersedBoundaryCondition(bottom=FluxBoundaryCondition(drag_u; discrete_form=true, parameters=p)))
    vbc = FieldBoundaryConditions(immersed=ImmersedBoundaryCondition(bottom=FluxBoundaryCondition(drag_v; discrete_form=true, parameters=p)))
    Fu = Forcing(u_force; parameters=(; Fu=-f₀ * V₀))
    Fv = Forcing(v_force; parameters=(; Fv=Cd_F * V₀^2 / g.H))

    model = HydrostaticFreeSurfaceModel(ibg;
        momentum_advection=WENO(order=5),
        tracer_advection=WENO(order=5),
        free_surface=SplitExplicitFreeSurface(ibg; cfl=0.7),
        tracers=:b,
        buoyancy=BuoyancyTracer(),
        coriolis=FPlane(f=f₀),
        closure=CATKEVerticalDiffusivity(),
        boundary_conditions=(u=ubc, v=vbc),
        forcing=(u=Fu, v=Fv))

    set!(model; u=(x, y, z) -> 1e-4 * V₀ / V₀_ref * randn(),
                v=(x, y, z) -> V₀ + 1e-4 * V₀ / V₀_ref * randn(),
                b=(x, y, z) -> N² * z)

    outdir = joinpath(out_root, name)
    mkpath(outdir)
    @info @sprintf("%s: %d x %d x %d, Δx = %.0f m, Δz = %.3f m, s = %g, drag %s, C_d nominal %.2e, forcing C_d %.2e",
                   name, g.Nx, g.Ny, g.Nz, g.Δh, g.Δz, c.s, c.fixed ? "fixed" : "log law per cell", Cd_nom, Cd_F)

    max_Δt = something(c.dt_cap, 10minutes * (g.Δh / 500))
    @info @sprintf("%s: max Δt %.0f s, wizard CFL %.2f, minimum fractional cell height %.2f", name, max_Δt, c.cfl, c.min_frac)
    simulation = Simulation(model; Δt=min(1minute, max_Δt), stop_time=days_run * days)
    wizard = TimeStepWizard(cfl=c.cfl, max_change=1.1, min_change=0.2, max_Δt=max_Δt)

    # Drag limit. The bottom drag is explicit and acts on the bottom cell alone,
    # damping at C_d |u| / h_cell; with h_cell a thin partial cell, the
    # advective Δt the wizard picks can exceed it (pcb_0.5, pcb_0.25 blew up;
    # _mf0.5 and _dt60 did not, 2026-12-01). So Δt <= DRAG_DT_FRAC h_min /
    # (C_d,max u_max), with h_min the thinnest fluid cell (the minimum fraction
    # of Δz on a PCB grid, Δz otherwise), C_d,max its C_d, u_max the domain's
    # largest |u| or |v| (an upper bound on the bottom speed). _nolim turns it off.
    u, v, w = model.velocities
    h_min = c.kind == "pcb" ? c.min_frac * g.Δz : g.Δz
    Cd_max = c.fixed ? Cd_fix : cd_log(h_min, z0)
    drag_limit(sim) = DRAG_DT_FRAC * h_min / (Cd_max * max(maximum(abs, u), maximum(abs, v), 1e-3))
    function step_size!(sim)
        wizard(sim)
        c.limit && (sim.Δt = min(sim.Δt, drag_limit(sim)))
        return nothing
    end
    simulation.callbacks[:wizard] = Callback(step_size!, IterationInterval(5))
    @info @sprintf("%s: drag limit %s, h_min %.3f m, C_d,max %.2e (Δt <= %.1f s at |u| = %.3f m/s)", name,
                   c.limit ? "on" : "off", h_min, Cd_max, DRAG_DT_FRAC * h_min / (Cd_max * V₀), V₀)

    b = model.tracers.b
    Vm = Field(Average(v)); Um = Field(Average(u)); KEm = Field(Average(0.5 * (u^2 + v^2)))
    ts = (t=Float64[], V=Float64[], U=Float64[], KE=Float64[])
    function record(sim)
        compute!(Vm); compute!(Um); compute!(KEm)
        push!(ts.t, time(sim))
        push!(ts.V, Array(interior(Vm))[1]); push!(ts.U, Array(interior(Um))[1]); push!(ts.KE, Array(interior(KEm))[1])
        return nothing
    end
    simulation.callbacks[:ts] = Callback(record, TimeInterval(1hour))
    progress(sim) = @info @sprintf("%s  t = %5.2f d  Δt = %6.1f s  V/V0 = %.4f  wall %s", name, time(sim) / day,
                                   sim.Δt, isempty(ts.V) ? NaN : ts.V[end] / V₀, prettytime(sim.run_wall_time))
    simulation.callbacks[:progress] = Callback(progress, TimeInterval(1day))

    t_last = max(0.0, days_run - 3) * days
    simulation.output_writers[:fields] = NetCDFWriter(model, (; u, v, w, b);
        filename=joinpath(outdir, "fields.nc"),
        schedule=SpecifiedTimes(collect(t_last:6hours:days_run * days)[2:end]...),
        overwrite_files=true)
    simulation.output_writers[:top] = NetCDFWriter(model, (; u, v);
        filename=joinpath(outdir, "top.nc"), indices=(:, :, g.Nz),
        schedule=TimeInterval(3hours), overwrite_files=true)

    try
        run!(simulation)
    catch err
        nan_report(model, name)
        rethrow(err)
    end
    # Oceananigans' NaN checker stops the run without throwing: that is a failure too
    if time(simulation) < simulation.stop_time - 1 || any(isnan, Array(interior(u)))
        nan_report(model, name)
        error(@sprintf("%s stopped at t = %.2f d of %.0f (NaN checker)", name, time(simulation) / day, days_run))
    end

    isfile(joinpath(outdir, "ts.nc")) && rm(joinpath(outdir, "ts.nc"))
    NCDataset(joinpath(outdir, "ts.nc"), "c") do ds
        defDim(ds, "time", length(ts.t))
        for (k, d) in pairs(ts)
            defVar(ds, k === :t ? "time" : String(k), d, ("time",))
        end
        a = ds.attrib
        a["case"] = name; a["kind"] = c.kind; a["fixed"] = Int(c.fixed); a["ff"] = Int(c.ff); a["scale"] = c.s
        a["dz"] = g.Δz; a["dx"] = g.Δh; a["Cd_nominal"] = Cd_nom; a["Cd_forcing"] = Cd_F; a["z0"] = z0
        a["V0"] = V₀; a["f0"] = f₀; a["N2"] = N²; a["Fv"] = Cd_F * V₀^2 / g.H; a["Fu"] = -f₀ * V₀
        a["Lx"] = g.Lx; a["Ly"] = g.Ly; a["Lz"] = g.Lz; a["H_shelf"] = g.H; a["crest"] = g.crest
        a["sigma"] = g.σ; a["x_s"] = g.x_s; a["L_s"] = g.L_s; a["y_s"] = g.y_s; a["min_frac"] = c.min_frac; a["max_dt"] = max_Δt; a["wizard_cfl"] = c.cfl
        a["wall_seconds"] = simulation.run_wall_time
    end
    write_bottom(joinpath(outdir, "bottom.nc"), c, zb, p)
    @info "$(name) done: V/V0 = $(ts.V[end] / V₀), wall $(prettytime(simulation.run_wall_time))"
    return nothing
end

# per column: the bottom fluid cell (index, height, C_d at its centre), from
# the same grid rebuilt on the CPU
function write_bottom(file, c, zb, p)
    ibg, _, g = build_grid(CPU(), c)
    kb = zeros(Int32, g.Nx, g.Ny); hb = zeros(g.Nx, g.Ny); cd = zeros(g.Nx, g.Ny)
    for j in 1:g.Ny, i in 1:g.Nx
        k = findfirst(k -> !immersed_cell(i, j, k, ibg), 1:g.Nz)
        isnothing(k) && continue
        kb[i, j] = k
        hb[i, j] = Δzᶜᶜᶜ(i, j, k, ibg)
        cd[i, j] = p.fixed ? p.Cd : cd_log(hb[i, j], p.z0)
    end
    xc = collect(range(g.Δh / 2, g.Lx - g.Δh / 2; length=g.Nx)); yc = collect(range(g.Δh / 2, g.Ly - g.Δh / 2; length=g.Ny))
    isfile(file) && rm(file)
    NCDataset(file, "c") do ds
        defDim(ds, "x", g.Nx); defDim(ds, "y", g.Ny)
        defVar(ds, "x", xc, ("x",)); defVar(ds, "y", yc, ("y",))
        defVar(ds, "zb", [zb(x, y) for x in xc, y in yc], ("x", "y"))
        defVar(ds, "kb", kb, ("x", "y")); defVar(ds, "hb", hb, ("x", "y")); defVar(ds, "Cd", cd, ("x", "y"))
    end
end

# where the first NaNs are, to tell a bottom-cell problem from a general one
function nan_report(model, name)
    ibg = model.grid
    for (nm, f) in pairs((; u=model.velocities.u, v=model.velocities.v, w=model.velocities.w, b=model.tracers.b))
        a = Array(interior(f))
        bad = findall(isnan, a)
        isempty(bad) && (@info "$(name): $(nm) has no NaN"; continue)
        I = bad[1]
        @error @sprintf("%s: %s has %d NaN of %d; first at (i, j, k) = %s, iteration %d, t = %.1f s",
                        name, nm, length(bad), length(a), string(Tuple(I)), iteration(model), time(model))
        ks = sort(unique(getindex.(bad, 3)))
        @error "$(name): $(nm) NaN levels k = $(ks[1:min(end, 12)])$(length(ks) > 12 ? " ..." : "")"
    end
    ib = ibg.immersed_boundary
    if hasproperty(ib, :fractional_bottom_index) && !isnothing(ib.fractional_bottom_index)
        try
            s = Array(parent(ib.fractional_bottom_index))     # halo 4 on each side
            @info @sprintf("%s: fractional bottom index, interior min %.3f max %.3f; with halos min %.3f max %.3f, %d non-finite",
                           name, minimum(s[5:end-4, 5:end-4, 1]), maximum(s[5:end-4, 5:end-4, 1]),
                           minimum(s), maximum(s), count(!isfinite, s))
        catch e
            @info "$(name): could not read the fractional bottom index: $(e)"
        end
    end
    return nothing
end

# Runs that finished (ts.nc written) are skipped, so resubmitting the job
# continues where a failure stopped it; a failed case is logged and the rest
# still run. Delete a case's folder to rerun it.
failed = String[]
for c in cases
    name = String(strip(c))
    if isfile(joinpath(out_root, name, "ts.nc"))
        @info "$(name): already done, skipped"
        continue
    end
    try
        run_case(name)
    catch err
        msg = sprint(showerror, err, catch_backtrace())
        @error "$(name) FAILED: " * first(msg, 4000)
        push!(failed, name)
    end
end
isempty(failed) ? (@info "All cases done.") : (@error "Failed: $(join(failed, ", "))")
