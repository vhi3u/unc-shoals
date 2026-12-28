# ═══════════════════════════════════════════════════════════════════════════
# flow_over_shoals_sweep.jl -- the shoal model, one run of a sweep
#
# A hydrostatic f-plane model of a depth-uniform coastal jet over a shelf with a
# shoal: the jet enters at the south (y = 0) and leaves at the north, both open;
# x = 0 is the coast, x = Lx is open. Included by src/sweep/sweep_driver.jl,
# which defines RUN, the run's settings (documented there), and moves to the
# output folder. The version with the older options (other bathymetries and east
# boundaries, periodic y, fronts, pulsed wind) is the git tag
# pre-cleanup-2026-12-20.
#
# Kernel functions use only const globals: a non-const global gets boxed, which
# fails to compile on the GPU.
# ═══════════════════════════════════════════════════════════════════════════

using Oceananigans
using Oceananigans.Units
using Oceananigans.Grids: Bounded, Closed, Open, znode, xnode, static_column_depthᶜᶜᵃ, minimum_zspacing
using Oceananigans.BoundaryConditions: ObliqueRadiation, TracerReservoir
using Oceananigans.Fields: interior
using Oceananigans.ImmersedBoundaries: PartialCellBottom
using Oceananigans.Models.BulkDragBoundaryConditions: speed²ᶠᶜᶜ, speed²ᶜᶠᶜ
using Oceananigans.Operators: Δzᶠᶜᶜ, Δzᶜᶠᶜ
using Oceananigans.OutputWriters
using Oceananigans.TurbulenceClosures
using Oceanostics: RossbyNumber, KineticEnergy, ErtelPotentialVorticity
using Oceanostics.ProgressMessengers: TimedMessenger
using NCDatasets
using Printf: @sprintf
using CUDA: has_cuda_gpu

# ═══════════════════════════════════════════════════════════════════════════
# Grid and bottom
# ═══════════════════════════════════════════════════════════════════════════
include(joinpath(@__DIR__, "bathymetry.jl"))

const run_tag = "sweep_$(RUN.run_label)"
const arch = has_cuda_gpu() ? GPU() : CPU()
const Lx, Ly, Lz = RUN.Lx, RUN.Ly, RUN.Lz
const Nx, Ny, Nz = round(Int, Lx / RUN.dx), round(Int, Ly / RUN.dx), round(Int, Lz / RUN.dz)
const x_break = RUN.cape_length + RUN.break_distance       # the shelf break, and the jet's offshore edge
const strip_width = 20e3                                   # the south and north relaxation strips
const east_bc = RUN.east_bc
east_bc in ("open", "oblique", "wall") || error("east_bc must be open, oblique or wall, got $(east_bc)")
const east_wall = east_bc == "wall"

# The bounds-preserving WENO limiter needs one more halo cell horizontally.
grid = RectilinearGrid(arch; size=(Nx, Ny, Nz), halo=(RUN.bounded_tracers ? (5, 5, 4) : (4, 4, 4)),
                       x=(0, Lx), y=(0, Ly), z=(-Lz, 0), topology=(east_wall ? Bounded : (Closed, Open), Open, Bounded))

const bottom = shoal_bottom(; RUN.Zs, RUN.L_s, RUN.Zsh, RUN.h_deep, ramp_width=RUN.shoreface_L, RUN.break_distance,
                            RUN.rise_width, RUN.taper_length, RUN.shoulder_length, RUN.sigma, y0=RUN.shoal_y0,
                            RUN.cape_length, RUN.cape_angle)
# Partial cells: the same drag and mixing as a staircase bottom, without its
# grid-scale noise in the near-bed w (src/test_bottom_cells.jl).
ib_grid = ImmersedBoundaryGrid(grid, RUN.partial_cells ?
    PartialCellBottom(bottom; minimum_fractional_cell_height=RUN.min_frac) : GridFittedBottom(bottom))

# ═══════════════════════════════════════════════════════════════════════════
# Water, rotation, wind
# ═══════════════════════════════════════════════════════════════════════════
const g_earth = 9.80665
const ρ₀ = 1024.0
const latitude = 35.2480
const f₀ = 2 * 7.292115e-5 * sind(latitude)                # 8.42e-5 s⁻¹
const inertial_period = 2π / f₀                            # 20.74 h
buoyancy = SeawaterBuoyancy()                              # linear equation of state

# Initial and inflow T(z), S(z): the CTD profiles south of the cape as straight
# lines through three points (-5, -15, -30 m), constant above and with deep_frac of
# the last slope below, the departures from the surface values scaled.
const T_surface, S_surface = 24.5378, 35.5830
const T_scale, S_scale, deep_frac = RUN.strat_scale_T, RUN.strat_scale_S, RUN.deep_strat_frac

# The corners are rounded over ~2.5 m by smoothing the slope, not the values, so
# T and S have no overshoot there (blending the lines themselves, as before
# 2026-12-21, left colder water over warmer at 0 to -3 m and -32 to -40 m).
# depth_below: the depth below z0, going smoothly to 0 above it.
@inline depth_below(z, z0) = 1.25 * log1p(exp(-(z - z0) / 1.25))
@inline function smooth_profile(z, v1, v2, v3)
    z1, z2, z3 = -5.0, -15.0, -30.0
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    d1, d2, d3 = depth_below(z, z1), depth_below(z, z2), depth_below(z, z3)
    return v1 - m12 * (d1 - d2) - m23 * (d2 - d3) - deep_frac * m23 * d3
end
@inline T_profile(z) = T_scale == 0 ? T_surface :
    smooth_profile(z, T_surface, T_surface + T_scale * (24.3073 - T_surface), T_surface + T_scale * (23.4116 - T_surface))
@inline S_profile(z) = S_scale == 0 ? S_surface :
    smooth_profile(z, S_surface, S_surface + S_scale * (35.9986 - S_surface), S_surface + S_scale * (36.1776 - S_surface))

# Uniform, steady wind along y, ramped up over ~2 inertial periods.
const τ_kinematic = RUN.wind_stress / ρ₀
const T_ramp = 2 * inertial_period
@inline wind_v_flux(x, y, t) = -τ_kinematic * (1 - exp(-t / T_ramp))

# ═══════════════════════════════════════════════════════════════════════════
# Bottom drag: quadratic, on the bottom facet only (drag on the side faces of
# the steps is unphysical and a source of grid-scale vorticity)
# ═══════════════════════════════════════════════════════════════════════════
const κ_vk = 0.4
const z₀ = RUN.z0
@inline Cd_log(Δz) = (κ_vk / log(Δz / 2 / z₀))^2          # log law at half the cell height
const Δz_min = minimum_zspacing(grid, Center(), Center(), Center())
const Cd_full = Cd_log(Δz_min)

# offshore_free_slip: full drag shallower than |Zsh| + 5 m, none deeper than
# |Zsh| + 15 m. The 50 m floor stands in for a deep ocean, where bottom drag
# would not spin eddies down in a day.
const drag_taper = RUN.offshore_free_slip
const drag_full_depth, drag_zero_depth = abs(RUN.Zsh) + 5.0, abs(RUN.Zsh) + 15.0
@inline drag_weight(k, grid) = drag_taper ?
    clamp((drag_zero_depth + znode(k, grid, Face())) / (drag_zero_depth - drag_full_depth), 0.0, 1.0) : 1.0

# drag_per_cell: C_d from each bottom cell's own height, so a thin partial cell
# gets its larger C_d and the drag does not drift with the vertical resolution.
const per_cell = RUN.drag_per_cell
@inline Cd_cell(Δz) = per_cell ? Cd_log(Δz) : Cd_full
@inline drag_u(i, j, k, grid, clock, fields) = @inbounds -Cd_cell(Δzᶠᶜᶜ(i, j, k, grid)) * drag_weight(k, grid) *
    sqrt(speed²ᶠᶜᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.u[i, j, k]
@inline drag_v(i, j, k, grid, clock, fields) = @inbounds -Cd_cell(Δzᶜᶠᶜ(i, j, k, grid)) * drag_weight(k, grid) *
    sqrt(speed²ᶜᶠᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.v[i, j, k]

no_flux = FluxBoundaryCondition(0.0)
u_bed = ImmersedBoundaryCondition(bottom=RUN.free_slip ? no_flux : FluxBoundaryCondition(drag_u, discrete_form=true))
v_bed = ImmersedBoundaryCondition(bottom=RUN.free_slip ? no_flux : FluxBoundaryCondition(drag_v, discrete_form=true))
floor_drag = RUN.free_slip || RUN.offshore_free_slip ? no_flux : BulkDrag(coefficient=Cd_full)     # the floor z = -Lz

# ═══════════════════════════════════════════════════════════════════════════
# The inflow: a depth-uniform jet over the shelf, from x ~ 3 km to the break
# ═══════════════════════════════════════════════════════════════════════════
# Edge widths pinned, not tied to Lx, so a wider domain has the same jet.
const v₀ = abs(RUN.v0)
const x_coast_edge = 3e3
const k_coast = 80 / 150e3                                 # e-folding 1875 m
const k_break = 40 / 150e3                                 # e-folding 3750 m
@inline break_sigmoid(x) = 1 / (1 + exp(k_break * (x - x_break)))
@inline v_jet(x) = v₀ * clamp((1 / (1 + exp(-k_coast * (x - x_coast_edge))) - 1) + break_sigmoid(x), 0.0, 1.0)

# Its geostrophic free surface, g dη/dx = f v_jet, with η = 0 at the coast.
@inline jet_integral(x) = log1p(exp(k_coast * (x - x_coast_edge))) / k_coast - x -
                          log1p(exp(-k_break * (x - x_break))) / k_break
@inline η_geo(x) = f₀ / g_earth * (v₀ * (jet_integral(x) - jet_integral(0.0)))

# Its transport through the wet part of y = 0, on the model's own grid.
const Q_in = sum(v_jet(x) * (Lx / Nx) * (Lz / Nz)
                 for x in Array(xnodes(grid, Center())) for z in Array(znodes(grid, Center())) if z > bottom(x, 0.0))

# ═══════════════════════════════════════════════════════════════════════════
# The wind's current at the y boundaries (wind_exterior)
# ═══════════════════════════════════════════════════════════════════════════
# A steady alongshore wind over a long coast drives a current everywhere, offshore
# included, that bottom drag balances, ~sqrt(tau / rho0 C_d) = 0.1 m/s at 0.03 N/m^2.
# With the no-wind jet at both ends and the transport pinned to the jet's, the
# domain cannot carry it and closes it inside (a return flow offshore, the jet
# pushed toward the north-east corner). wind_exterior = true: the exterior is the
# jet plus that current, from C_d v|v| = C_d v_jet|v_jet| + tau / rho0 in each column
# (whatever holds the jet up stays), following the wind's ramp and a spin-up time
# |Zsh| / (C_d |v_w|); used for v (south strip target, south and north radiation),
# the barotropic V and its geostrophic eta (south, north, and eta on the east). The
# transport at the ends is then left to Flather, toward that ramped exterior: a pin
# is read once by Oceananigans, so it could only be the spun-up Q_in + Q_wind from
# t = 0, which blew up a downwelling test (-0.03: Q_wind -0.43 Sv against the jet's
# +0.15) within 3 days at 2.5 km. With wind_stress 0 nothing changes.
const wind_ext = RUN.wind_exterior && RUN.wind_stress != 0
const a_wind = τ_kinematic / Cd_full                       # v_w^2, signed (m^2/s^2)
const T_spin = wind_ext ? abs(RUN.Zsh) / (Cd_full * sqrt(abs(a_wind))) : 1.0
const Δx_c = Lx / Nx
@inline v_spun(x) = (A = v_jet(x)^2 + a_wind; sign(A) * sqrt(abs(A)))
@inline wind_on(t) = ifelse(wind_ext, (1 - exp(-t / T_ramp)) * (1 - exp(-t / T_spin)), zero(t))
@inline v_ext(x, t) = v_jet(x) + wind_on(t) * (v_spun(x) - v_jet(x))
# eta of the exterior at column i: eta_geo plus f/g times the wind current's integral from the coast
@inline function η_ext(i, grid, t)
    η = η_geo(xnode(i, grid, Center()))
    wind_ext || return η
    Δη = zero(η)
    for i′ in 1:i
        x′ = xnode(i′, grid, Center())
        Δη += ifelse(i′ == i, 0.5, 1.0) * (v_spun(x′) - v_jet(x′)) * Δx_c
    end
    return η + f₀ / g_earth * wind_on(t) * Δη
end
const Q_wind = wind_ext ? sum((v_spun(x) - v_jet(x)) * (Lx / Nx) * (Lz / Nz)
                              for x in Array(xnodes(grid, Center())) for z in Array(znodes(grid, Center())) if z > bottom(x, 0.0)) : 0.0

# ═══════════════════════════════════════════════════════════════════════════
# Relaxation strips
# ═══════════════════════════════════════════════════════════════════════════
# South: all fields to the inflow; without it the jet, sheared by bottom drag,
# recirculates along the boundary. North: T and S to the inflow's, and u to 0,
# with v left free, so the shoal's cross-shelf transport is not forced back onto
# the shelf. Relaxation faster than the inertial period radiates inertia-gravity
# waves. The analysis leaves both strips out.
@inline v_target(x, y, z, t) = v_ext(x, t)
@inline T_target(x, y, z, t) = T_profile(z)
@inline S_target(x, y, z, t) = S_profile(z)

south_mask = PiecewiseLinearMask{:y}(center=0.0, width=strip_width)
north_mask = PiecewiseLinearMask{:y}(center=Ly, width=strip_width)
south(target) = Relaxation(; rate=1 / (RUN.inflow_tau_hours * hours), mask=south_mask, target)
north(target, τ_hours) = Relaxation(; rate=1 / (τ_hours * hours), mask=north_mask, target)

# flow_strips: the strips follow the exterior flow (with wind_exterior; else the no-wind jet). Where the wind
# turns the exterior current southward (downwelling), the south end is where water
# leaves, and relaxing it to the inflow there makes a front at the strip's edge (the
# east-wall ripples of a Wm03 test); the north end is where it enters. Each column of
# the south strip is weighted by s(x, t) = clamp(1 + v_ext / v_gate, 0, 1) (1 where the
# exterior flows north or not at all, 0 once it flows south faster than v_gate); the
# north strip's own terms (u sponge, T, S) by 1 - n, with n(x, t) = clamp(-v_ext / v_gate,
# 0, 1), and an inflow strip at the north, the south's terms and rate, by n. Without wind
# or with northward wind (v_ext >= 0 everywhere) s = 1, n = 0: the strips as before.
# Without wind (or without wind_exterior) v_ext = v_jet, s = 1, n = 0, and the functor is term for
# term the separate south/north relaxations below (same masks, rates and targets), so flow_strips
# may be on in every run: it is what carries the east band, which a no-wind run with an east wall
# needs as much as a wind run.
const flow_strips = RUN.flow_strips
const v_gate = 0.02
# One forcing per field, all three strip terms together: outside both strips it returns
# 0 at once, and inside them v_ext is computed once. (Twelve separate terms, each
# computing v_ext over the whole grid, ran 3.8x slower than run 21 on an A100.)
struct ExteriorV end
@inline strip_target(a::Number, ve, x, y, z, t) = a
@inline strip_target(::ExteriorV, ve, x, y, z, t) = ve
@inline strip_target(a, ve, x, y, z, t) = a(x, y, z, t)
# east_relax_width > 0: an east band in the same functor, relaxing to the same targets
# (u 0, v v_ext, T and S the profiles) at a rate rising as cos^2 from 0 at the band's
# inner edge to 1 / east_relax_hours at x = Lx.
struct EastBand
    x0::Float64
    W::Float64
end
@inline function (b::EastBand)(x)
    d = clamp((x - b.x0) / b.W, zero(x), one(x))     # 0 at the inner edge, 1 at the east edge
    return sin(oftype(x, π / 2) * d)^2
end
struct FlowStrips{MS, MN, A}
    rate_in::Float64    # south strip (where the exterior flows north) and north inflow strip
    rate_out::Float64   # the north strip's own term (0: none)
    rate_east::Float64  # the east band at x = Lx (0: none)
    south_mask::MS
    north_mask::MN
    east_band::EastBand
    target::A
end
@inline function (s::FlowStrips)(x, y, z, t, φ)
    ms = s.south_mask(x, y, z)
    mn = s.north_mask(x, y, z)
    me = s.rate_east * s.east_band(x)
    (ms == 0) & (mn == 0) & (me == 0) && return zero(φ)
    ve = v_ext(x, t)
    n = clamp(-ve / v_gate, zero(ve), one(ve))      # north inflow weight
    so = clamp(1 + ve / v_gate, zero(ve), one(ve))  # south strip weight
    return (s.rate_in * (ms * so + mn * n) + s.rate_out * mn * (1 - n) + me) * (strip_target(s.target, ve, x, y, z, t) - φ)
end
const east_band = EastBand(Lx - max(RUN.east_relax_width, 1.0), max(RUN.east_relax_width, 1.0))
const rate_east = RUN.east_relax_width > 0 ? 1 / (RUN.east_relax_hours * hours) : 0.0
RUN.east_relax_width > 0 && !flow_strips && error("east_relax_width needs flow_strips = true")
flow_strip(name, rate_out, target) =
    Forcing(FlowStrips(1 / (RUN.inflow_tau_hours * hours), rate_out, rate_east, south_mask, north_mask, east_band, target);
            field_dependencies=name)

const rate_sponge = RUN.outflow_sponge ? 1 / (RUN.outflow_sponge_hours * hours) : 0.0
forcing = if flow_strips
    (u = flow_strip(:u, rate_sponge, 0.0),
     v = flow_strip(:v, RUN.outflow_sponge_v ? rate_sponge : 0.0, ExteriorV()),
     T = flow_strip(:T, 1 / (RUN.north_ts_hours * hours), T_target),
     S = flow_strip(:S, 1 / (RUN.north_ts_hours * hours), S_target))
else
    (u = RUN.outflow_sponge ? (south(0.0), north(0.0, RUN.outflow_sponge_hours)) : south(0.0),
     v = RUN.outflow_sponge && RUN.outflow_sponge_v ? (south(v_target), north(v_target, RUN.outflow_sponge_hours)) :
                                                      south(v_target),
     T = (south(T_target), north(T_target, RUN.north_ts_hours)),
     S = (south(S_target), north(S_target, RUN.north_ts_hours)))
end

# ═══════════════════════════════════════════════════════════════════════════
# Open boundaries
# ═══════════════════════════════════════════════════════════════════════════
# South and north: oblique radiation toward the jet (v) and 0 (u). The
# barotropic transport is Flather's, with its net pinned to the jet's at both
# ends so the mean sea level cannot drift, and the geostrophic η outside (with
# η = 0 it would fight the jet's own balance). T, S: a reservoir of the inflow's
# water. Developed in src/test_open_boundaries.jl.
@inline v_exterior(x, z, t) = v_ext(x, t)
@inline T_exterior(x, z, t) = T_profile(z)
@inline S_exterior(x, z, t) = S_profile(z)
@inline V_exterior(i, k, grid, clock, fields) = v_ext(xnode(i, grid, Center()), clock.time) * static_column_depthᶜᶜᵃ(i, 1, grid)
@inline η_exterior(i, k, grid, clock, fields) = η_ext(i, grid, clock.time)
@inline η_east(j, k, grid, clock, fields) = η_ext(grid.Nx, grid, clock.time)

south_scheme = ObliqueRadiation(inflow_timescale=1hour, outflow_timescale=30days)
north_scheme = ObliqueRadiation(inflow_timescale=1day, outflow_timescale=30days)
reservoir = TracerReservoir(inflow_length_scale=10e3, outflow_length_scale=10e3)
V_flather = wind_ext ? GravityWaveRadiationBoundaryCondition((V_exterior, η_exterior)) :
                       GravityWaveRadiationBoundaryCondition((V_exterior, η_exterior); target_transport=Q_in)
# free_east_north: the wind's current may come in through the east and leave through the
# north. The north transport is left to Flather (not pinned), and the east barotropic
# condition takes its exterior U and eta from the column inside (zero gradient), so it
# no longer holds the east at the no-wind sea level with no net flow (with only the
# north freed, a 2.5 km Wp03 test was the base run to 0.001 Sv after 5 days).
const free_east_north = RUN.free_east_north
V_flather_north = free_east_north ? GravityWaveRadiationBoundaryCondition((V_exterior, η_exterior)) : V_flather
@inline U_east_in(j, k, grid, clock, fields) = @inbounds fields.U[grid.Nx, j, 1]
@inline η_east_in(j, k, grid, clock, fields) = @inbounds fields.η[grid.Nx, j, 1]

# East: zero gradient on u, T and S, so the wind's Ekman layer leaves and enters
# freely; v free; no net transport, with the jet's η outside. A viscous strip
# inside it (east_sponge_width > 0, below; off by default) damps small scales there.
@inline u_east(j, k, grid, clock, fields) = @inbounds fields.u[grid.Nx, j, k]

# east_bc = "oblique": u and v radiated (ObliqueRadiation, as at the north) toward the
# exterior, u = 0 and v = v_ext; T and S reservoirs of the profiles; U as for "open".
# east_bc = "wall": closed (no normal flow, free slip, no tracer flux), usually with an
# east band (east_relax_width) to damp what reaches it.
east_scheme = ObliqueRadiation(inflow_timescale=1day, outflow_timescale=30days)
@inline v_east_exterior(y, z, t) = v_ext(Lx, t)
u_east_bc = east_bc == "oblique" ? NormalFlowBoundaryCondition(0.0; scheme=east_scheme) :
                                   NormalFlowBoundaryCondition(u_east; discrete_form=true)
east_kw(bc) = east_wall ? (;) : (; east=bc)
v_east_kw = east_bc == "oblique" ? (; east=ValueBoundaryCondition(v_east_exterior; scheme=east_scheme)) : (;)
tracer_east(exterior) = east_bc == "oblique" ? ValueBoundaryCondition(exterior; scheme=reservoir) : GradientBoundaryCondition(0)

u_bcs = FieldBoundaryConditions(; immersed=u_bed, bottom=floor_drag, top=no_flux, east_kw(u_east_bc)...,
                                south=ValueBoundaryCondition(0.0; scheme=south_scheme),
                                north=ValueBoundaryCondition(0.0; scheme=north_scheme))
v_bcs = FieldBoundaryConditions(; immersed=v_bed, bottom=floor_drag, top=FluxBoundaryCondition(wind_v_flux), v_east_kw...,
                                south=NormalFlowBoundaryCondition(v_exterior; scheme=south_scheme),
                                north=NormalFlowBoundaryCondition(v_exterior; scheme=north_scheme))
tracer_bcs(exterior) = FieldBoundaryConditions(; east_kw(tracer_east(exterior))...,
                                               south=ValueBoundaryCondition(exterior; scheme=reservoir),
                                               north=ValueBoundaryCondition(exterior; scheme=reservoir))
U_east_bc = free_east_north ? GravityWaveRadiationBoundaryCondition((U_east_in, η_east_in)) :
                              GravityWaveRadiationBoundaryCondition((0.0, wind_ext ? η_east : η_geo(Lx)))
U_bcs = FieldBoundaryConditions(ib_grid, (Face(), Center(), nothing); east_kw(U_east_bc)...)
V_bcs = FieldBoundaryConditions(south=V_flather, north=V_flather_north)
boundary_conditions = (; u=u_bcs, v=v_bcs, T=tracer_bcs(T_exterior), S=tracer_bcs(S_exterior), U=U_bcs, V=V_bcs)

# ═══════════════════════════════════════════════════════════════════════════
# Mixing and advection
# ═══════════════════════════════════════════════════════════════════════════
closure = (CATKEVerticalDiffusivity(),)
if RUN.nu4 > 0 || RUN.kappa4 > 0
    closure = (closure..., HorizontalScalarBiharmonicDiffusivity(ν=RUN.nu4, κ=RUN.kappa4))
end
if RUN.east_sponge_width > 0 && RUN.east_sponge_visc > 0
    const strip_x0, strip_W, strip_ν = Lx - RUN.east_sponge_width, RUN.east_sponge_width, RUN.east_sponge_visc
    @inline ν_east(x, y, z) = strip_ν * sin(oftype(x, π / 2) * clamp((x - strip_x0) / strip_W, zero(x), one(x)))^2
    @inline ν_east(x, y, z, t) = ν_east(x, y, z)           # Oceananigans calls it with and without a time
    closure = (closure..., HorizontalScalarDiffusivity(ν=ν_east))
end
length(closure) == 1 && (closure = only(closure))

# bounded_tracers: keep T and S within the initial profile's range. The
# limiter's guarantee holds for a summed Courant number below 1/2.
bounded_weno(range) = WENO(order=5, bounds=range, maximum_courant_number=0.45)
z_fine = range(-Lz, 0, length=2001)
tracer_weno(profile, scale) = RUN.bounded_tracers && scale != 0 ? bounded_weno(extrema(profile.(z_fine))) : WENO(order=5)
tracers = (:T, :S)
tracer_advection = (T=tracer_weno(T_profile, T_scale), S=tracer_weno(S_profile, S_scale))

model = HydrostaticFreeSurfaceModel(ib_grid; momentum_advection=WENO(order=5), tracer_advection,
                                    free_surface=SplitExplicitFreeSurface(ib_grid; cfl=0.7),
                                    tracers, buoyancy, coriolis=FPlane(; latitude), closure,
                                    boundary_conditions, forcing)

# ═══════════════════════════════════════════════════════════════════════════
# Time stepping
# ═══════════════════════════════════════════════════════════════════════════
# max_Δt = 90 s at dx = 250 m, scaled with dx: Adams-Bashforth 2 amplifies grid-scale
# internal waves (mode-1 speed c = 0.41 m/s in 50 m) when Δt is too long for them, which
# the advective CFL of the wizard does not see. In a box of still water at 250 m they
# grow at Δt >= 150 s and decay at <= 120 s. With 5 min, as before 2026-12-21, they grew
# offshore: rms w' 3 mm/s and a false C_BC patch in the north corner.
# min_change 0.2, checked every 5 steps: with dz << dx a spike in w can cut the
# stable Δt by 4 at once, which the default 0.5 cannot follow.
max_Δt = 90seconds * (RUN.dx / 250)
simulation = Simulation(model, Δt=1minutes, stop_time=RUN.sim_days * days)
conjure_time_step_wizard!(simulation, IterationInterval(5); cfl=0.7, max_Δt, min_change=0.2)

# The bottom drag is explicit and acts on the bottom cell alone, so on a thin
# partial cell it can limit Δt before advection does.
if RUN.partial_cells && !RUN.free_slip
    const h_thin = RUN.min_frac * Δz_min
    function limit_Δt_by_drag!(sim)
        u, v, _ = sim.model.velocities
        speed = max(maximum(abs, u), maximum(abs, v), 1e-3)
        sim.Δt = min(sim.Δt, 0.5 * h_thin / (Cd_cell(h_thin) * speed))
        return nothing
    end
    simulation.callbacks[:drag_dt_limit] = Callback(limit_Δt_by_drag!, IterationInterval(5))
end

# Every 10 steps: stop on a non-finite value, naming the field and its first
# column (otherwise a blow-up surfaces as InexactError: Int64(NaN)).
function check_finite(sim)
    fields = merge(sim.model.velocities, (T=sim.model.tracers.T, S=sim.model.tracers.S))
    bad = String[]
    for (name, field) in pairs(fields)
        column_max = Array(vec(maximum(abs, interior(field), dims=(2, 3))))
        i = findfirst(!isfinite, column_max)
        isnothing(i) || push!(bad, @sprintf("%s from x = %.1f km", name, (i - 0.5) * Lx / Nx / 1e3))
    end
    isempty(bad) || error("BLOW-UP in $(RUN.run_label) at day $(round(time(sim) / days, digits=3)), " *
                          "iteration $(iteration(sim)), Δt = $(round(sim.Δt, digits=1)) s: non-finite $(join(bad, "; "))")
    return nothing
end
simulation.callbacks[:check_finite] = Callback(check_finite, IterationInterval(10))

# Oceanostics' progress messenger, once per simulated day: iteration, % done, time,
# Δt, wall time (total and per step), max velocities, CFL numbers, max viscosity.
simulation.callbacks[:progress] = Callback(TimedMessenger(), TimeInterval(1day))

# ═══════════════════════════════════════════════════════════════════════════
# Output
# ═══════════════════════════════════════════════════════════════════════════
u, v, w = model.velocities
T, S = model.tracers.T, model.tracers.S
b_op = Oceananigans.Models.buoyancy_operation(model)
u_c = @at (Center, Center, Center) u
v_c = @at (Center, Center, Center) v
w_c = @at (Center, Center, Center) w
Ro = @at (Center, Center, Center) RossbyNumber(model)      # ζ / f
KE = KineticEnergy(model)
PV = @at (Center, Center, Center) ErtelPotentialVorticity(model, u, v, w, b_op, model.coriolis)

# Snapshots every 6 h: daily ones would alias the 20.7 h inertial period.
slice_fields = (; u_c, v_c, w_c, T, S, Ro, KE, PV)
slices = (top  = (:, :, Nz),
          midy = (:, clamp(round(Int, Ny * RUN.shoal_y0 / Ly), 1, Ny), :),     # along the shoal's axis
          midx = (round(Int, Nx / 5), :, :))
for (name, indices) in pairs(slices)
    simulation.output_writers[name] = NetCDFWriter(model, slice_fields; indices, filename="$(name)_$(run_tag).nc",
                                                   schedule=TimeInterval(6hours), overwrite_files=true)
end

# Means and second moments for the fluxes and the eddy energy budget
# (<u'v'> = <uv> - <u><v>, in post-processing).
average_fields = (; u_c, v_c, w_c,
                  uu=Field(u_c * u_c), vv=Field(v_c * v_c), ww=Field(w_c * w_c),
                  uv=Field(u_c * v_c), uw=Field(u_c * w_c), vw=Field(v_c * w_c), T, S,
                  uT=Field(u_c * T), uS=Field(u_c * S), vT=Field(v_c * T), vS=Field(v_c * S),
                  wT=Field(w_c * T), wS=Field(w_c * S), b=Field(b_op), bb=Field(b_op * b_op))
average_interval = 5days
simulation.output_writers[:time_avg_3d] = NetCDFWriter(model, average_fields; filename="time_avg_3d_$(run_tag).nc",
    schedule=AveragedTimeInterval(average_interval, window=average_interval), overwrite_files=true)

# The run's settings, and the names the MATLAB tools read
NCDataset("sweep_metadata_$(run_tag).nc", "c") do ds
    crest_length = RUN.shoreface_L / 2 + RUN.L_s - RUN.taper_length
    eos = buoyancy.equation_of_state
    for (name, value) in pairs(merge(RUN, (; crest_length, tip_depth=RUN.Zs,       # as tools/capeprofile_bottom.m
            shoal_length=RUN.cape_length + crest_length, crest_start=RUN.cape_length,
            jet_xs=x_break, rise_mid=x_break, open_y=1, open_east=1,
            wind_stress_mean=RUN.wind_stress, front_alpha=eos.thermal_expansion, front_beta=eos.haline_contraction)))
        ds.attrib[String(name)] = value isa Bool ? Int(value) : value
    end
end

# Start from the jet in geostrophic balance. After the output writers, so the
# time averages' record at t = 0 stays a placeholder of zeros.
set!(model, u=0.0, v=(x, y, z) -> v_jet(x), T=(x, y, z) -> T_profile(z), S=(x, y, z) -> S_profile(z), e=1e-6)
set!(model, η=(x, y, z) -> η_geo(x))

strips = "strips $(RUN.inflow_tau_hours) h south, $(RUN.north_ts_hours) h north, " *
         (RUN.east_sponge_width > 0 ? "viscous $(RUN.east_sponge_width / 1e3) km east" : "none east") *
         (wind_ext ? @sprintf("; wind exterior (v_w %.3f m/s, spin-up %.1f h, Q_in %.3f + Q_wind %.3f Sv, ends not pinned)",
                              sign(a_wind) * sqrt(abs(a_wind)), T_spin / 3600, Q_in / 1e6, Q_wind / 1e6) : "") *
         (free_east_north ? "; east and north transport free" : "") *
         (flow_strips ? "; strips follow the exterior flow (v_gate $(v_gate) m/s)" : "") *
         (east_bc == "open" ? "" : "; east $(east_bc)") *
         (rate_east > 0 ? "; east band $(RUN.east_relax_width / 1e3) km, $(RUN.east_relax_hours) h at the edge" : "")
drag = RUN.free_slip ? "none" : (RUN.offshore_free_slip ? "shelf only" : "everywhere") * ", z0 = $(RUN.z0) m"
@info """
$(RUN.run_label)  ($(PARAMS_NAME) run $(RUN.run_index), on $(arch isa GPU ? "GPU" : "CPU"))
  shoal    Z_s = $(RUN.Zs) m, L_s = $(RUN.L_s / 1e3) km, sigma = $(RUN.sigma / 1e3) km, at y = $(RUN.shoal_y0 / 1e3) km
  shelf    Z_sh = $(RUN.Zsh) m, $(RUN.shoreface_L / 1e3) km ramp, break at x = $(x_break / 1e3) km to $(RUN.h_deep) m$(RUN.cape_length > 0 ? ", $(RUN.cape_length / 1e3) km cape" : "")
  grid     $(Lx / 1e3) x $(Ly / 1e3) km x $(Lz) m, dx = $(RUN.dx) m, dz = $(RUN.dz) m ($Nx x $Ny x $Nz)
  flow     v0 = $(RUN.v0) m/s, wind stress = $(RUN.wind_stress) N/m^2
  mixing   bottom drag $drag; nu4 = $(RUN.nu4), kappa4 = $(RUN.kappa4) m^4/s
  edges    $strips
  running  $(RUN.sim_days) days, into $(OUTPUT_DIR)"""

run!(simulation)
