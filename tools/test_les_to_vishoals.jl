# julia --project=. tools/test_les_to_vishoals.jl
#
# Checks tools/les_to_vishoals.jl against real Oceananigans output: a tiny
# model written with the same writers as src/les_diamond_real.jl (bounded x,
# periodic y, fields u, v, w, b, ωz, slices top = (:, :, Nz) and
# axis_xz = (:, j, :)). The flow must be divergence-free, since set! on a
# NonhydrostaticModel projects out any divergence. v = V + B x / Lx (uniform
# in y, so ∂y v = 0), u = w = 0. Known centre values:
#   v_c = V + B x_c / Lx         v is on y faces: tests the periodic-y wrap
#   Ro  = B / (Lx f)             ωz = ∂x v sits on x AND y faces: tests the
#                                bounded-x average (Nx + 1 faces) and the
#                                periodic-y one; exact away from the x walls,
#                                where the wall face's ∂x v uses the halo
#   KE  = v_c² / 2
using Test
using Oceananigans
using NCDatasets
include(joinpath(@__DIR__, "les_to_vishoals.jl"))

dir = mktempdir()
tag = basename(dir)
Nx, Ny, Nz = 8, 6, 4
Lx, Ly, Lz = 800.0, 600.0, 40.0
f = 1e-4
grid = RectilinearGrid(CPU(); size=(Nx, Ny, Nz), x=(0, Lx), y=(0, Ly), z=(-Lz, 0),
                       topology=(Bounded, Periodic, Bounded))
model = NonhydrostaticModel(grid; buoyancy=BuoyancyTracer(), tracers=:b, coriolis=FPlane(; f))
V, B = 0.1, 0.05
set!(model, u=0, v=(x, y, z) -> V + B * x / Lx, w=0, b=(x, y, z) -> 1e-5 * z)
u, v, w = model.velocities
b = model.tracers.b
ωz = Field(∂x(v) - ∂y(u))
fields2d = (; u, v, w, b, ωz)
simulation = Simulation(model; Δt=1.0, stop_iteration=1)
for (name, idx) in ((:top, (:, :, Nz)), (:axis_xz, (:, 3, :)))
    simulation.output_writers[name] = NetCDFWriter(model, fields2d; filename=joinpath(dir, "$(name).nc"),
        indices=idx, schedule=IterationInterval(1), overwrite_files=true)
end
NCDataset(joinpath(dir, "metadata.nc"), "c") do ds
    ds.attrib["f"] = f
end
run!(simulation)

main(dir)

@testset "LES slices to vishoals files" begin
    for (prefix, nx, ny, nz) in (("top_", Nx, Ny, 1), ("midy_", Nx, 1, Nz))
        NCDataset(joinpath(dir, prefix * tag * ".nc")) do ds
            @test size(ds["u_c"]) == (nx, ny, nz, 2)
            x = ds["x_caa"][:]; y = ds["y_aca"][:]
            @test length(x) == nx && length(y) == ny
            # first record: the initial state, exactly as set
            @test maximum(abs, ds["u_c"][:, :, :, 1]) < 1e-12
            vc = ds["v_c"][:, :, :, 1]
            @test all(isapprox.(vc, V .+ B .* reshape(x, :, 1, 1) ./ Lx; rtol=1e-6))
            Ro = ds["Ro"][:, :, :, 1]
            @test all(isapprox.(Ro[2:end-1, :, :], B / (Lx * f); rtol=1e-5))
            @test all(isapprox.(ds["KE"][:, :, :, 1], vc .^ 2 ./ 2; rtol=1e-5))
            @test ds["z_aac"][:] |> length == nz
        end
    end
end
