# julia --project=. tools/test_energy_conversion.jl
#
# Checks eddy_budget in tools/energy_conversion.jl on synthetic record means
# whose production terms are known exactly:
#   - a lateral shear layer V = a x with <u'v'> = c gives HSP = -a c
#   - vertical shear U = s z with <u'w'> = d gives VSP = -s d
#   - <w'T'> = q, <w'S'> = r gives BC = g(α q - β r): warm water rising
#     (q > 0) releases potential energy, BC > 0
#   - the covariances are taken about the record means (mean(uv) - U V)
#   - dry cells are zero and do not contaminate wet neighbours' derivatives
#   - a mean front B(x) gives |∇h B| = its slope
using Test
include(joinpath(@__DIR__, "energy_conversion.jl"))

const nx, ny, nz = 12, 10, 8
const Δx, Δy, Δz = 250.0, 250.0, 1.0
const α, β = 1.67e-4, 7.80e-4
x = [(i - 0.5) * Δx for i in 1:nx, j in 1:ny, k in 1:nz]
z = [-(nz - k + 0.5) * Δz for i in 1:nx, j in 1:ny, k in 1:nz]

function synthetic(; a=1e-5, c=2e-4, s=1e-3, d=-3e-5, q=1e-6, r=0.0, Tx=0.0)
    U = s .* z
    V = a .* x
    W = fill(1e-4, size(x))
    T = 24.0 .+ Tx .* x
    S = fill(35.5, size(x))
    # products whose covariance about the means is c, d, q, r exactly
    (u=U, v=V, w=W,
     uu=U .^ 2 .+ 1e-3, vv=V .^ 2 .+ 2e-3, ww=W .^ 2 .+ 1e-6,
     uv=U .* V .+ c, uw=U .* W .+ d, vw=V .* W,
     T=T, S=S, wT=W .* T .+ q, wS=W .* S .+ r)
end

interior(a) = a[3:end-2, 3:end-2, 3:end-2]

@testset "eddy budget" begin
    wet = trues(nx, ny, nz)

    @testset "horizontal shear production" begin
        b = eddy_budget(synthetic(a=1e-5, c=2e-4, s=0.0, d=0.0), Δx, Δy, Δz, wet, α, β)
        @test all(interior(b.HSP) .≈ -1e-5 * 2e-4)
        # down-gradient momentum flux (c a < 0) feeds the eddies
        b2 = eddy_budget(synthetic(a=1e-5, c=-2e-4, s=0.0, d=0.0), Δx, Δy, Δz, wet, α, β)
        @test all(interior(b2.HSP) .> 0)
    end

    @testset "vertical shear production" begin
        b = eddy_budget(synthetic(a=0.0, c=0.0, s=1e-3, d=-3e-5), Δx, Δy, Δz, wet, α, β)
        @test all(interior(b.VSP) .≈ 3e-8)
    end

    @testset "buoyancy production" begin
        b = eddy_budget(synthetic(q=1e-6, r=0.0), Δx, Δy, Δz, wet, α, β)
        @test all(b.BC .≈ G * α * 1e-6)
        @test all(b.BC .> 0)
        # salty water rising is dense water rising: BC < 0
        b2 = eddy_budget(synthetic(q=0.0, r=1e-6), Δx, Δy, Δz, wet, α, β)
        @test all(b2.BC .≈ -G * β * 1e-6)
    end

    @testset "EKE about the record means" begin
        b = eddy_budget(synthetic(), Δx, Δy, Δz, wet, α, β)
        @test all(b.EKE .≈ (1e-3 + 2e-3 + 1e-6) / 2)
    end

    @testset "mean front gradient" begin
        b = eddy_budget(synthetic(Tx=1e-4), Δx, Δy, Δz, wet, α, β)
        @test all(interior(b.gradB) .≈ G * α * 1e-4)
    end

    @testset "dry cells" begin
        dry = trues(nx, ny, nz)
        dry[1:4, :, :] .= false        # land on the west
        m = synthetic(a=1e-5, c=2e-4, s=0.0, d=0.0)
        # garbage in the dry cells must not leak into the wet ones
        m = map(a -> (b = copy(a); b[1:4, :, :] .= 1e6; b), m)
        b = eddy_budget(m, Δx, Δy, Δz, dry, α, β)
        @test all(b.HSP[1:4, :, :] .== 0)
        @test all(b.HSP[5:end, :, :] .≈ -1e-5 * 2e-4)   # one-sided at the coast, exact for linear V
    end
end
