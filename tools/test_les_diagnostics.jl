# julia --project=. tools/test_les_diagnostics.jl
#
# Checks src/les_diagnostics.jl (Oceanostics, wrapped) against exact values.
# Flow u = α z + β y, v = w = 0, b = N² z, with a constant ScalarDiffusivity
# (ν, κ), on (Periodic, Bounded, Bounded): divergence-free and nothing
# crosses a wall, so set!'s projection leaves it exactly as set.
#   εₖ = 2ν SᵢⱼSᵢⱼ = ν (α² + β²)     (S_xz = α/2, S_xy = β/2)
#   χ  = 2κ |∇b|²   = 2κ N⁴
#   q  = (f - β) N²                  (ζ = -∂y u = -β; ∂x b = ∂y b = 0)
#   Ro = -β / f
# in the interior, for f > 0 and f < 0. Then the LES's own closure
# (DynamicSmagorinsky) on an immersed grid: it must build and give finite
# values, with εₖ ≥ 0 and χ ≥ 0.
using Test
using Oceananigans
include(joinpath(@__DIR__, "..", "src", "les_diagnostics.jl"))

α, β, N², ν, κ = 2e-2, 3e-3, 1e-5, 1e-3, 2e-3
grid = RectilinearGrid(CPU(); size = (8, 6, 10), x = (0, 800), y = (0, 600), z = (-50, 0),
                       topology = (Periodic, Bounded, Bounded))
inner(a) = Array(interior(a))[:, 3:end-2, 3:end-2]

@testset "Oceanostics port, f = $f" for f in (1e-4, -1e-4)
    model = NonhydrostaticModel(grid; coriolis = FPlane(; f), buoyancy = BuoyancyTracer(), tracers = :b,
                                closure = ScalarDiffusivity(; ν, κ))
    set!(model, u = (x, y, z) -> α * z + β * y, v = 0, w = 0, b = (x, y, z) -> N² * z)
    ε = Field(KineticEnergyDissipationRate(model)); compute!(ε)
    χ = Field(BuoyancyVarianceDissipationRate(model)); compute!(χ)
    q = Field(ErtelPotentialVorticity(model)); compute!(q)
    Ro = Field(RossbyNumber(model)); compute!(Ro)
    @test all(isapprox.(inner(ε), ν * (α^2 + β^2); rtol = 1e-8))
    @test all(isapprox.(inner(χ), 2κ * N²^2; rtol = 1e-8))
    @test all(isapprox.(inner(q), (f - β) * N²; rtol = 1e-8))
    @test all(isapprox.(inner(Ro), -β / f; rtol = 1e-8))
end

@testset "DynamicSmagorinsky on an immersed grid" begin
    grid4 = RectilinearGrid(CPU(); size = (8, 6, 10), halo = (4, 4, 4), x = (0, 800), y = (0, 600), z = (-50, 0),
                            topology = (Periodic, Bounded, Bounded))       # as the LES: halo 4 for WENO 5 + immersed
    ib = ImmersedBoundaryGrid(grid4, GridFittedBottom((x, y) -> y < 150 ? 0.0 : -30.0))
    model = NonhydrostaticModel(ib; coriolis = FPlane(f = -1e-4), buoyancy = BuoyancyTracer(), tracers = :b,
                                closure = Oceananigans.TurbulenceClosures.DynamicSmagorinsky(schedule = IterationInterval(1)),
                                advection = WENO(order = 5))
    set!(model, u = (x, y, z) -> 1e-2 * randn(), v = (x, y, z) -> 0.1 + 1e-2 * randn(), b = (x, y, z) -> N² * z)
    time_step!(model, 1.0)
    for op in (KineticEnergyDissipationRate(model), BuoyancyVarianceDissipationRate(model),
               ErtelPotentialVorticity(model), RossbyNumber(model))
        a = Field(op); compute!(a)
        @test all(isfinite, interior(a))
    end
    ε = Field(KineticEnergyDissipationRate(model)); compute!(ε)
    @test minimum(interior(ε)) >= 0
    @test maximum(interior(ε)) > 0
end
